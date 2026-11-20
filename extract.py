"""
extract.py - API d'extraction des coordonnées géométriques 3D.

Rôle :
Extraire en une seule passe les repères squelettiques 3D complets d'une vidéo
(Corps 33 pts, Main Gauche 21 pts, Main Droite 21 pts = 225 dimensions + pistes cinématiques)
et retourner un dictionnaire Python standardisé (ou exporter un fichier JSON).

UTILISATION :
1. Comme librairie Python :
    ```python
    import extract

    # Retourne un dict contenant video_info, kinematic_tracks et features_225
    coords = extract.extract_coordinates("ma_video.mp4")

    # Avec sauvegarde JSON
    coords = extract.extract_coordinates("ma_video.mp4", output_json="coords.json")
    ```

2. En ligne de commande :
    ```bash
    python extract.py ma_video.mp4 -o coords.json
    python extract.py ma_video.mp4 --stdout -q
    ```

TODO : 
- Adapter extract_coordinates aux landmarks choisi (lignes 230-345)
- Proposer un export en .npz dans le main, ajouter un arg --npz (add_argument) et une fonction save_coordinates_npz

"""

import os
import sys
import json
import pickle
import argparse
from typing import Optional, Union, Dict, Any, List
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class NumpyEncoder(json.JSONEncoder):
    """Encodeur JSON convertissant automatiquement les tableaux et scalaires NumPy."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return round(float(obj), 5)
        elif isinstance(obj, np.ndarray):
            return np.round(obj.astype(np.float32), 5).tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def _normalize_coords_dict(raw: Dict[str, Any], video_path: Optional[str] = None, fps_override: Optional[float] = None) -> Dict[str, Any]:
    """
    Standardise un dictionnaire de coordonnées
    """
    if "video_info" in raw and "kinematic_tracks" in raw:
        res = raw.copy()
        if fps_override is not None:
            res["video_info"]["fps"] = float(fps_override)
            total_f = res["video_info"]["total_frames"]
            res["video_info"]["duration_sec"] = round(float(total_f / fps_override), 3)
        return res

    # Adaptation d'un format plat (legacy .landmarks.pkl)
    vpath = video_path or raw.get("video_path", "unknown.mp4")
    fps = float(fps_override if fps_override is not None else raw.get("fps", 25.0))
    if any(k in os.path.basename(vpath).lower() for k in ["boston-la", "siblings"]) and abs(fps - 15.0) < 1.0:
        fps = 30.0

    total_frames = int(raw.get("total_frames", len(raw.get("wrist_R", []))))
    width = int(raw.get("width", 0))
    height = int(raw.get("height", 0))
    duration_sec = round(float(total_frames / fps), 3) if fps > 0 else 0.0

    standardized: Dict[str, Any] = {
        "video_info": {
            "file_name": os.path.basename(vpath),
            "file_path": os.path.abspath(vpath) if os.path.exists(vpath) else vpath,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_sec": duration_sec,
            "resolution": {"width": width, "height": height}
        },
        "kinematic_tracks": {
            "wrist_R": raw.get("wrist_R", []),
            "wrist_L": raw.get("wrist_L", []),
            "fingers_R": raw.get("fingers_R", []),
            "fingers_L": raw.get("fingers_L", []),
            "shoulders_y": raw.get("shoulders_y", [0.5] * total_frames),
            "is_blank": raw.get("is_blank", [False] * total_frames)
        },
        "features_225": raw.get("features_225", None)
    }
    return standardized


def extract_coordinates(
    video_path: str,
    output_json: Optional[str] = None,
    use_cache: bool = True,
    require_full_skeleton: bool = True,
    fps_override: Optional[float] = None,
    model_path: str = "holistic_landmarker.task",
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Extrait les coordonnées géométriques 3D d'une vidéo via MediaPipe Holistic.

    Paramètres :
    -----------
    video_path : str
        Chemin vers la vidéo source (.mp4, .avi, etc.).
    output_json : Optional[str]
        Si spécifié, exporte le dictionnaire complet au format JSON.
    use_cache : bool
        Si True, utilise et met à jour le fichier cache `<video_path>.landmarks.pkl`.
    require_full_skeleton : bool
        Si True, garantit la présence de la matrice complète `features_225` (T, 225)
        nécessaire aux modèles d'inférence (Multi-Stream, Transformer, GRU).
    fps_override : Optional[float]
        Permet de forcer le framerate de la vidéo.
    model_path : str
        Chemin vers le modèle MediaPipe `holistic_landmarker.task`.
    verbose : bool
        Affiche l'avancement dans la console si True.

    Retourne :
    ---------
    Dict[str, Any] : Dictionnaire standardisé contenant `video_info`, `kinematic_tracks` et `features_225`.
    """
    cache_path = f"{video_path}.landmarks.pkl"

    # 1. Vérification du cache existant
    if use_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                cached_raw = pickle.load(f)
            cached_dict = _normalize_coords_dict(cached_raw, video_path=video_path, fps_override=fps_override)
            has_225 = cached_dict.get("features_225") is not None and len(cached_dict["features_225"]) > 0
            if not require_full_skeleton or has_225:
                if verbose:
                    print(f"Coordonnées chargées depuis le cache : '{cache_path}'")
                if output_json:
                    save_coordinates_json(cached_dict, output_json, verbose=verbose)
                return cached_dict
        except Exception:
            pass

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Fichier vidéo introuvable : '{video_path}'")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modèle MediaPipe introuvable : '{model_path}'")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo : '{video_path}'")

    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_override is not None:
        fps = float(fps_override)
    else:
        fps = float(raw_fps)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if verbose:
        print(f"Extraction géométrique Holistic : '{os.path.basename(video_path)}' ({width}x{height} @ {fps:.2f} FPS, {total_frames} frames)")

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5
    )

    wrist_R: List[Optional[np.ndarray]] = []
    wrist_L: List[Optional[np.ndarray]] = []
    fingers_R: List[Optional[np.ndarray]] = []
    fingers_L: List[Optional[np.ndarray]] = []
    shoulders_y: List[float] = []
    blank_frames: List[bool] = []

    pose_seq: List[np.ndarray] = []
    lh_seq: List[np.ndarray] = []
    rh_seq: List[np.ndarray] = []

    frame_idx = 0
    last_ts_ms = -1

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            ts_ms = int((frame_idx / fps) * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray_mean = float(np.mean(rgb))
            is_blank = bool((gray_mean > 240.0) or (gray_mean < 15.0))
            blank_frames.append(is_blank)

            r_wrist = None
            r_fingers = None
            l_wrist = None
            l_fingers = None
            sh_y = 0.5 # shoulder height utilisé dans segment.py

            p_arr = np.zeros((33, 3), dtype=np.float32)
            l_arr = np.zeros((21, 3), dtype=np.float32)
            r_arr = np.zeros((21, 3), dtype=np.float32)

            if not is_blank:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect_for_video(mp_img, ts_ms)

                # Pose (33 points)
                if res.pose_landmarks and len(res.pose_landmarks) >= 33:
                    p_arr = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks[:33]], dtype=np.float32)
                    sh_y = float(0.5 * (res.pose_landmarks[11].y + res.pose_landmarks[12].y))

                # Main droite (21 points)
                if res.right_hand_landmarks and len(res.right_hand_landmarks) >= 21:
                    rh = res.right_hand_landmarks[:21]
                    r_arr = np.array([[lm.x, lm.y, lm.z] for lm in rh], dtype=np.float32)
                    r_wrist = r_arr[0].copy() # position moyenne du poignet pour segment.py
                    r_fingers = np.mean(r_arr[[4, 8, 12, 16, 20]], axis=0).astype(np.float32) # position moyenne du bout des doigts pour segment.py
                elif res.pose_landmarks and len(res.pose_landmarks) > 16:
                    p = res.pose_landmarks[16]
                    r_wrist = np.array([p.x, p.y, p.z], dtype=np.float32)
                    r_fingers = r_wrist.copy()

                # Main gauche (21 points)
                if res.left_hand_landmarks and len(res.left_hand_landmarks) >= 21:
                    lh = res.left_hand_landmarks[:21]
                    l_arr = np.array([[lm.x, lm.y, lm.z] for lm in lh], dtype=np.float32)
                    l_wrist = l_arr[0].copy()  # position moyenne du poignet pour segment.py
                    l_fingers = np.mean(l_arr[[4, 8, 12, 16, 20]], axis=0).astype(np.float32)  # position moyenne du bout des doigts pour segment.py
                elif res.pose_landmarks and len(res.pose_landmarks) > 15:
                    p = res.pose_landmarks[15]
                    l_wrist = np.array([p.x, p.y, p.z], dtype=np.float32)
                    l_fingers = l_wrist.copy()

            wrist_R.append(r_wrist)
            fingers_R.append(r_fingers)
            wrist_L.append(l_wrist)
            fingers_L.append(l_fingers)
            shoulders_y.append(sh_y)

            pose_seq.append(p_arr)
            lh_seq.append(l_arr)
            rh_seq.append(r_arr)

            frame_idx += 1
            if verbose and (frame_idx % 50 == 0 or frame_idx == total_frames):
                pct = (frame_idx / max(1, total_frames)) * 100.0
                print(f"  > [{pct:5.1f}%] {frame_idx}/{total_frames} frames extraites...")

    cap.release()

    # Calcul de la matrice 3D normalisée (T, 225) centrée sur le cou
    T = frame_idx
    if T > 0:
        pose_np = np.nan_to_num(np.array(pose_seq, dtype=np.float32))
        lh_np = np.nan_to_num(np.array(lh_seq, dtype=np.float32))
        rh_np = np.nan_to_num(np.array(rh_seq, dtype=np.float32))

        neck = 0.5 * (pose_np[:, 11:12, :] + pose_np[:, 12:13, :])
        pose_norm = pose_np - neck
        lh_norm = lh_np - neck
        rh_norm = rh_np - neck

        features_225 = np.concatenate([
            pose_norm.reshape(T, -1),
            lh_norm.reshape(T, -1),
            rh_norm.reshape(T, -1)
        ], axis=1).astype(np.float32)
    else:
        features_225 = np.zeros((0, 225), dtype=np.float32)

    duration_sec = round(float(frame_idx / fps), 3) if fps > 0 else 0.0

    # Mettre en cache les données traitées (optionnel)
    cache_payload = {
        "video_info": {
            "file_name": os.path.basename(video_path),
            "file_path": os.path.abspath(video_path),
            "fps": round(fps, 2),
            "total_frames": int(frame_idx),
            "duration_sec": duration_sec,
            "resolution": {"width": width, "height": height}
        },
        "kinematic_tracks": {
            "wrist_R": wrist_R,
            "wrist_L": wrist_L,
            "fingers_R": fingers_R,
            "fingers_L": fingers_L,
            "shoulders_y": shoulders_y,
            "is_blank": blank_frames
        },
        "features_225": features_225,
        "wrist_R": wrist_R,
        "wrist_L": wrist_L,
        "fingers_R": fingers_R,
        "fingers_L": fingers_L,
        "shoulders_y": shoulders_y,
        "is_blank": blank_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": int(frame_idx)
    }

    if use_cache:
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(cache_payload, f)
            if verbose:
                print(f"Coordonnées sauvegardées dans le cache : '{cache_path}'")
        except Exception:
            pass

    result_dict = {
        "video_info": cache_payload["video_info"],
        "kinematic_tracks": cache_payload["kinematic_tracks"],
        "features_225": features_225
    }

    if output_json:
        save_coordinates_json(result_dict, output_json, verbose=verbose)

    return result_dict


def save_coordinates_json(coords_dict: Dict[str, Any], output_json: str, verbose: bool = True) -> None:
    """Sauvegarde le dictionnaire de coordonnées au format JSON."""
    out_dir = os.path.dirname(output_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coords_dict, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    if verbose:
        print(f"Coordonnées géométriques exportées dans : '{output_json}'")


def load_coordinates(
    source: Union[Dict[str, Any], str],
    require_full_skeleton: bool = False,
    fps_override: Optional[float] = None,
    use_cache: bool = True,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Charge ou résout des coordonnées géométriques depuis :
    - un `dict` Python déjà en mémoire,
    - un fichier `.json` exporté par `extract.py`,
    - un fichier cache `.landmarks.pkl`,
    - ou directement un fichier vidéo (`.mp4`, `.avi`, `.mov`, `.mkv`).
    """
    if isinstance(source, dict):
        return _normalize_coords_dict(source, fps_override=fps_override)

    if not isinstance(source, str):
        raise TypeError("La source de coordonnées doit être un dictionnaire (dict) ou un chemin de fichier (str).")

    if not os.path.exists(source):
        raise FileNotFoundError(f"Source introuvable : '{source}'")

    ext = os.path.splitext(source)[1].lower()
    if ext == ".json":
        with open(source, "r", encoding="utf-8") as f:
            data = json.load(f)
        norm = _normalize_coords_dict(data, fps_override=fps_override)
        if norm.get("features_225") is not None:
            norm["features_225"] = np.array(norm["features_225"], dtype=np.float32)
        return norm

    if ext == ".pkl":
        with open(source, "rb") as f:
            data = pickle.load(f)
        return _normalize_coords_dict(data, fps_override=fps_override)

    # Sinon c'est un fichier vidéo
    return extract_coordinates(
        video_path=source,
        use_cache=use_cache,
        require_full_skeleton=require_full_skeleton,
        fps_override=fps_override,
        verbose=verbose
    )


def main():
    parser = argparse.ArgumentParser(
        description="extract.py - API d'extraction des coordonnées géométriques 3D (MediaPipe Holistic)"
    )
    parser.add_argument("video_path", help="Chemin vers la vidéo d'entrée (.mp4, .avi, etc.)")
    parser.add_argument("-o", "--output", default=None,
                        help="Chemin du fichier JSON de sortie (défaut: <nom_video>_coords.json)")
    parser.add_argument("--stdout", action="store_true",
                        help="Affiche le JSON directement sur la sortie standard (stdout)")
    parser.add_argument("--no_save", action="store_true",
                        help="Ne sauvegarde pas de fichier JSON sur le disque")
    parser.add_argument("--fps", type=float, default=None,
                        help="Forcer le framerate (FPS) de la vidéo")
    parser.add_argument("--model", default="holistic_landmarker.task",
                        help="Chemin vers holistic_landmarker.task")
    parser.add_argument("--no_cache", action="store_true",
                        help="Désactive l'utilisation du cache .landmarks.pkl")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Mode silencieux sans affichage de progression")
    args = parser.parse_args()

    if args.no_save or args.stdout:
        target_json = args.output if (args.output and not args.no_save) else None
    else:
        base_name = os.path.splitext(os.path.basename(args.video_path))[0]
        target_json = args.output or f"{base_name}_coords.json"

    is_verbose = not args.quiet and not args.stdout

    coords = extract_coordinates(
        video_path=args.video_path,
        output_json=target_json,
        use_cache=not args.no_cache,
        require_full_skeleton=True,
        fps_override=args.fps,
        model_path=args.model,
        verbose=is_verbose
    )

    if is_verbose:
        v_info = coords["video_info"]
        f_shape = coords["features_225"].shape if isinstance(coords["features_225"], np.ndarray) else (0, 0)
        print("\n" + "=" * 65)
        print("EXTRACTION GÉOMÉTRIQUE TERMINÉE")
        print("=" * 65)
        print(f"Vidéo          : {v_info['file_name']} ({v_info['duration_sec']}s @ {v_info['fps']} FPS)")
        print(f"Total Frames   : {v_info['total_frames']}")
        print(f"Tenseur 3D     : {f_shape[0]} frames x {f_shape[1]} dimensions (Pose + Mains)")
        print("=" * 65)

    if args.stdout:
        print(json.dumps(coords, indent=2, ensure_ascii=False, cls=NumpyEncoder))


if __name__ == "__main__":
    main()
