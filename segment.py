"""
segment.py - API de segmentation temporelle des signes

Rôle :
Prendre en entrée les coordonnées géométriques (dict ou JSON issues de `extract.py`,
ou directement un chemin vidéo), calculer la cinématique (vitesses 2D, filtre de
Savitzky-Golay, énergie cinétique, courbure spatiale) et retourner un dictionnaire
standardisé des segments de signes détectés.

UTILISATION :
1. Comme LIBRAIRIE Python :
    ```python
    import extract
    import segment

    # À partir du dict de coordonnées (en mémoire)
    coords = extract.extract_coordinates("ma_video.mp4")
    seg_dict = segment.segment_video(coords)

    # Ou directement depuis un fichier JSON de coordonnées ou une vidéo
    seg_dict = segment.segment_video("ma_video_coords.json", output_json="segments.json")
    ```

2. En LIGNE DE COMMANDE (CLI) :
    ```bash
    # Depuis un JSON de coordonnées ou une vidéo
    python segment.py ma_video_coords.json -o segments.json
    python segment.py ma_video.mp4 -o segments.json
    ```
"""

import os
import sys
import json
import argparse
from typing import Optional, Union, Dict, Any, List
import numpy as np
import cv2
from scipy.signal import savgol_filter, find_peaks

from extract import load_coordinates, NumpyEncoder


# =====================================================================
# 1. HYPERPARAMETRES
# =====================================================================
DEFAULT_PARAMS: Dict[str, Any] = {
    "min_sign_sec": 0.3032,
    "prominence": 0.0616,
    "velocity_thresh": 0.4784,
    "signing_space_margin": 0.176,
    "gap_max_sec": 0.2941,
    "valley_rel_depth": 0.496,
    "min_peak_thresh": 0.2372,
    "min_split_ratio": 1.6121,
    "epenthesis_trim_ratio": 0.2542,
    "curvature_weight": 0.3956,
    "enable_sub_split": True
}

DEFAULT_PARAMS_FILE = ""
# Format fonctionnel minimal du fichier en .JSON
"""
{
    "best_parameters": {
        "min_sign_sec": 0.35,
        "prominence": 0.3,
        "velocity_thresh": 0.65,
        "signing_space_margin": 0.16,
        "gap_max_sec": 0.4,
        "valley_rel_depth": 0.25,
        "enable_sub_split": false
    }
}
"""


def load_segmentation_parameters(params: Optional[Union[dict, str]] = None) -> Dict[str, Any]:
    """Charge les hyperparamètres"""
    if isinstance(params, dict): # params = dict
        merged = DEFAULT_PARAMS.copy()
        merged.update(params)
        return merged

    if isinstance(params, str) and os.path.exists(params): # params = chemin vers .json
        with open(params, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("best_parameters", data)
        merged = DEFAULT_PARAMS.copy()
        merged.update(cfg)
        return merged

    if DEFAULT_PARAMS_FILE:
        here_dir = os.path.dirname(os.path.abspath(__file__)) # loads automatically DEFAULT_PARAMS_FILE if no correct params
        candidate_path = os.path.join(here_dir, DEFAULT_PARAMS_FILE)
        if os.path.isfile(candidate_path):
            with open(candidate_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg = data.get("best_parameters", data)
            merged = DEFAULT_PARAMS.copy()
            merged.update(cfg)
            return merged

    return DEFAULT_PARAMS.copy()


# =====================================================================
# 2. CALCULS CINÉMATIQUES ET FILTRAGE DE SAVITZKY-GOLAY
# =====================================================================

def fill_small_gaps(arr: np.ndarray, is_valid: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """Interpole linéairement les courtes pertes de détection"""
    N = len(arr)
    out = arr.copy()
    i = 0
    while i < N:
        if not is_valid[i]:
            start_gap = i
            while i < N and not is_valid[i]:
                i += 1
            end_gap = i
            gap_len = end_gap - start_gap
            if gap_len <= max_gap and start_gap > 0 and end_gap < N:
                v_start = out[start_gap - 1]
                v_end = out[end_gap]
                for g in range(gap_len):
                    alpha = (g + 1) / (gap_len + 1) # facteur lineaire dans [0, 1]
                    out[start_gap + g] = (1.0 - alpha) * v_start + alpha * v_end
                    is_valid[start_gap + g] = True
        else:
            i += 1
    return out


def compute_kinematics(coords_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calcule les grandeurs cinématiques (vitesses 2D, énergie lissée par Savitzky-Golay,
    courbure spatiale 2D) à partir du dictionnaire de coordonnées issu de `extract.py`.
    """
    if "kinematic_tracks" in coords_data:
        tracks = coords_data["kinematic_tracks"]
        v_info = coords_data["video_info"]
        fps = float(v_info["fps"])
        N = int(v_info["total_frames"])
    else:
        tracks = coords_data
        fps = float(coords_data["fps"])
        N = int(coords_data["total_frames"])

    dt = 1.0 / max(1.0, fps)

    def to_clean_array(track_list, dim=3):
        # Remplace les data None par des 0
        arr = np.zeros((N, dim), dtype=np.float32)
        valid = np.zeros(N, dtype=bool)
        for idx, val in enumerate(track_list):
            if val is not None:
                v_np = np.asarray(val, dtype=np.float32)
                if v_np.size >= dim and not np.any(np.isnan(v_np[:dim])):
                    arr[idx] = v_np[:dim]
                    valid[idx] = True
        return arr, valid

    wr_R, is_valid_R = to_clean_array(tracks["wrist_R"], 3) # trajectoire du poignet (N, 3)
    wr_L, is_valid_L = to_clean_array(tracks["wrist_L"], 3) # trajectoire du poignet (N, 3)
    fg_R, _ = to_clean_array(tracks["fingers_R"], 3) # trajectoire de la moyenne du bout des doigts (N, 3)
    fg_L, _ = to_clean_array(tracks["fingers_L"], 3) # trajectoire de la moyenne du bout des doigts (N, 3)
    sh_y = np.asarray(tracks.get("shoulders_y", [0.5] * N), dtype=np.float32) # shoulder height (N, 1)

    wr_R = fill_small_gaps(wr_R, is_valid_R, max_gap=4)
    wr_L = fill_small_gaps(wr_L, is_valid_L, max_gap=4)
    fg_R = fill_small_gaps(fg_R, is_valid_R.copy(), max_gap=4)
    fg_L = fill_small_gaps(fg_L, is_valid_L.copy(), max_gap=4)

    # Projection en 2D
    wr_R_2d = wr_R[:, :2]
    wr_L_2d = wr_L[:, :2]
    fg_R_2d = fg_R[:, :2]
    fg_L_2d = fg_L[:, :2]

    # 1. Vitesses 2D instantanées
    v_wr_R = np.zeros(N, dtype=np.float32)
    v_wr_L = np.zeros(N, dtype=np.float32)
    v_fg_R = np.zeros(N, dtype=np.float32)
    v_fg_L = np.zeros(N, dtype=np.float32)
    disp_r = np.zeros((N, 2), dtype=np.float32)
    disp_l = np.zeros((N, 2), dtype=np.float32)

    for i in range(1, N):
        if is_valid_R[i] and is_valid_R[i - 1]:
            disp_r[i] = wr_R_2d[i] - wr_R_2d[i - 1] # dO_r(i-1)O_r(i)
            v_wr_R[i] = np.linalg.norm(disp_r[i]) * fps # v = d/t = d*f
            v_fg_R[i] = np.linalg.norm(fg_R_2d[i] - fg_R_2d[i - 1]) * fps
        if is_valid_L[i] and is_valid_L[i - 1]:
            disp_l[i] = wr_L_2d[i] - wr_L_2d[i - 1]
            v_wr_L[i] = np.linalg.norm(disp_l[i]) * fps
            v_fg_L[i] = np.linalg.norm(fg_L_2d[i] - fg_L_2d[i - 1]) * fps

    # 2. Énergie cinétique 2D combinée
    E_R = 0.5 * (v_wr_R ** 2 + 0.3 * v_fg_R ** 2)
    E_L = 0.5 * (v_wr_L ** 2 + 0.3 * v_fg_L ** 2)
    E_total = np.maximum(E_R, E_L)

    # 3. Courbure angulaire de trajectoire
    def compute_direction_change(disp, speed):
        norms = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-6
        unit_tangents = disp / norms
        dots = np.sum(unit_tangents[:-1] * unit_tangents[1:], axis=1)
        dots = np.clip(dots, -1.0, 1.0)
        angles = np.arccos(dots)
        angles = np.pad(angles, (1, 0), mode="edge")
        angles[speed < 0.40] = 0.0 # ignorer si vitesse faible
        return angles

    curvature_R = compute_direction_change(disp_r, v_wr_R)
    curvature_L = compute_direction_change(disp_l, v_wr_L)
    curvature_max = np.maximum(curvature_R, curvature_L)

    # 4. Lissage Savitzky-Golay
    window_length = 9
    if window_length >= N:
        window_length = max(3, N if N % 2 != 0 else N - 1)

    if window_length >= 3 and N >= window_length:
        E_smooth = savgol_filter(E_total, window_length=window_length, polyorder=2)
        E_smooth = np.maximum(E_smooth, 0.0) # couper les valeurs négatives
        v_R_smooth = savgol_filter(v_wr_R, window_length=window_length, polyorder=2)
        v_L_smooth = savgol_filter(v_wr_L, window_length=window_length, polyorder=2)
    else:
        E_smooth, v_R_smooth, v_L_smooth = E_total, v_wr_R, v_wr_L

    return {
        "E_raw": E_total,
        "E_smooth": E_smooth,
        "v_R": v_wr_R,
        "v_L": v_wr_L,
        "v_R_smooth": v_R_smooth,
        "v_L_smooth": v_L_smooth,
        "curvature": curvature_max,
        "wr_R_2d": wr_R_2d,
        "wr_L_2d": wr_L_2d,
        "is_valid_R": is_valid_R,
        "is_valid_L": is_valid_L,
        "sh_y": sh_y,
        "fps": fps,
        "N": N
    }


# =====================================================================
# 3. DÉTECTION DES FRONTIÈRES DE SIGNES
# =====================================================================

def detect_sign_boundaries(
    kinematics: Dict[str, Any],
    min_sign_sec: float = 0.3032,
    prominence: float = 0.0616,
    velocity_thresh: float = 0.4784,
    signing_space_margin: float = 0.176,
    gap_max_sec: float = 0.2941,
    valley_rel_depth: float = 0.496,
    enable_sub_split: bool = True,
    min_peak_thresh: float = 0.2372,
    min_split_ratio: float = 1.6121,
    epenthesis_trim_ratio: float = 0.2542,
    curvature_weight: float = 0.3956,
    min_active_vel: float = 0.0
) -> Dict[str, Any]:
    """
    Exécute la segmentation temporelle à partir des données cinématiques.
    """
    fps = kinematics["fps"]
    N = kinematics["N"]
    E_smooth = kinematics["E_smooth"]
    v_R_smooth = kinematics["v_R_smooth"]
    v_L_smooth = kinematics["v_L_smooth"]
    v_max_smooth = np.maximum(v_R_smooth, v_L_smooth)

    wr_R_2d = kinematics["wr_R_2d"] # trajectoire du poignet (N, 3)
    wr_L_2d = kinematics["wr_L_2d"] # trajectoire du poignet (N, 3)
    is_valid_R = kinematics["is_valid_R"]
    is_valid_L = kinematics["is_valid_L"]
    sh_y = kinematics["sh_y"] # shoulder height trajectoire

    min_dist_frames = max(2, int(min_sign_sec * fps))

    curv = kinematics.get("curvature", np.zeros(N, dtype=np.float32)) # max curvature
    # metric_sig is kinematic energy like
    if curvature_weight > 0:
        metric_sig = E_smooth / (1.0 + curvature_weight * curv)
    else:
        metric_sig = E_smooth

    # 1. Espace gestuel
    in_space_R = is_valid_R & (wr_R_2d[:, 1] < (sh_y + signing_space_margin)) & (wr_R_2d[:, 1] > 0.10)
    in_space_L = is_valid_L & (wr_L_2d[:, 1] < (sh_y + signing_space_margin)) & (wr_L_2d[:, 1] > 0.10)
    in_signing_space = in_space_R | in_space_L # left OR right hand in space

    if min_active_vel > 0.0:
        is_moving_R = is_valid_R & (v_R_smooth > min_active_vel)
        is_moving_L = is_valid_L & (v_L_smooth > min_active_vel)
        active_in_space = (in_space_R & is_moving_R) | (in_space_L & is_moving_L)
        is_active_frame = (is_valid_R | is_valid_L) & (active_in_space | (v_max_smooth > velocity_thresh))
    else:
        is_active_frame = (is_valid_R | is_valid_L) & (in_signing_space | (v_max_smooth > velocity_thresh)) # at least one hand in space and moving frame * N

    # 2. Fermeture morphologique
    gap_max_frames = int(gap_max_sec * fps)
    is_active_clean = is_active_frame.copy()
    gap_s = None
    for i in range(N):
        if not is_active_clean[i]:
            if gap_s is None:
                gap_s = i
        else:
            if gap_s is not None:
                if (i - gap_s) < gap_max_frames and gap_s > 0:
                    is_active_clean[gap_s:i] = True
                gap_s = None

    # 3. Blocs d'activité continus avec mains dans l'espace de travail
    blocks = [] # [(frame_start, frame_end), ...]
    in_b = False
    start_b = 0
    for i in range(N):
        if is_active_clean[i] and not in_b:
            in_b = True
            start_b = i
        elif not is_active_clean[i] and in_b:
            in_b = False
            blocks.append((start_b, i))
    if in_b:
        blocks.append((start_b, N - 1))

    # 4. Découpage intra-bloc avec les variations cinétiques
    final_signs = []
    boundaries = []

    for s, e in blocks: # s : frame start, e : frame end
        dur_f = e - s
        if dur_f < min_dist_frames: # ignore small blocks
            continue

        block_sig = metric_sig[s:e] # kinematic energy list of the block
        split_points = [0]

        min_split_len = int(min_split_ratio * min_dist_frames) # minimum sub-block size
        if enable_sub_split and dur_f >= min_split_len: # is block large enough to split ?
            valleys, _ = find_peaks(-block_sig, distance=min_dist_frames, prominence=prominence) # prominence = handling noise
            for v in valleys:
                if v < min_dist_frames or (dur_f - v) < min_dist_frames:
                    continue
                left_peak = np.max(block_sig[:v]) if v > 0 else 0.0 # left valley sign duration in frames
                right_peak = np.max(block_sig[v:]) if v < len(block_sig) else 0.0 # right valley sign duration in frames
                min_surrounding = min(left_peak, right_peak)
                if min_surrounding > min_peak_thresh and block_sig[v] < (valley_rel_depth * min_surrounding): # are the two new signs long enough ?
                    split_points.append(v)
                    boundaries.append(s + v)

        split_points.append(dur_f)
        split_points = sorted(set(split_points))

        # 5. Centrage du signe autour du maximum d'énergie
        for k in range(len(split_points) - 1):
            sub_s = s + split_points[k] # sub start
            sub_e = s + split_points[k + 1] # sub end
            seg_len = sub_e - sub_s

            if seg_len >= min_dist_frames:
                if epenthesis_trim_ratio > 0 and seg_len > (min_dist_frames + 2):
                    sub_sig = E_smooth[sub_s:sub_e]
                    peak_val = np.max(sub_sig) # peak value
                    thresh_val = epenthesis_trim_ratio * peak_val # x% of the peak value

                    # Cut the values under the treashold value
                    trimmed_s = sub_s
                    for t_idx in range(sub_s, min(sub_s + seg_len // 3, sub_e - min_dist_frames)):
                        if E_smooth[t_idx] < thresh_val:
                            trimmed_s = t_idx + 1
                        else:
                            break

                    trimmed_e = sub_e
                    for t_idx in range(sub_e - 1, max(sub_e - seg_len // 3, trimmed_s + min_dist_frames), -1):
                        if E_smooth[t_idx] < thresh_val:
                            trimmed_e = t_idx
                        else:
                            break

                    if (trimmed_e - trimmed_s) >= min_dist_frames: # is cut sub-block long enough
                        sub_s = trimmed_s
                        sub_e = trimmed_e

                seg_e = E_smooth[sub_s:sub_e]
                avg_energy = round(float(np.mean(seg_e)), 2) if len(seg_e) > 0 else 0.0 # avg energy of the entire sign
                peak_energy = round(float(np.max(seg_e)), 2) if len(seg_e) > 0 else 0.0 # max energy of the sign

                # determination of the dominant hand depending on hand speed
                r_mag = float(np.mean(v_R_smooth[sub_s:sub_e])) if len(v_R_smooth[sub_s:sub_e]) > 0 else 0.0
                l_mag = float(np.mean(v_L_smooth[sub_s:sub_e])) if len(v_L_smooth[sub_s:sub_e]) > 0 else 0.0
                if r_mag > 1.6 * max(1e-4, l_mag):
                    dom_hand = "right"
                elif l_mag > 1.6 * max(1e-4, r_mag):
                    dom_hand = "left"
                else:
                    dom_hand = "both"

                # store sign infos
                final_signs.append({
                    "sign_id": len(final_signs) + 1,
                    "start_frame": int(sub_s),
                    "end_frame": int(sub_e),
                    "start_time": round(float(sub_s / fps), 3),
                    "end_time": round(float(sub_e / fps), 3),
                    "duration": round(float((sub_e - sub_s) / fps), 3),
                    "avg_energy": avg_energy,
                    "peak_energy": peak_energy,
                    "dominant_hand": dom_hand
                })
                boundaries.append(sub_s)
                boundaries.append(sub_e)

    boundary_frames = sorted(set(boundaries))
    is_resting = ~is_active_clean # not is_active_clean for each frame

    return {
        "boundaries": [int(b) for b in boundary_frames],
        "is_resting": is_resting,
        "sign_segments": final_signs
    }


# =====================================================================
# 4. DÉCOUPE VIDÉO OPTIONNELLE
# =====================================================================

def cut_sign_clips(
    video_path: str,
    signs: List[Dict[str, Any]],
    output_dir: str = "detected_signs",
    padding_frames: int = 5,
    verbose: bool = True
) -> List[Dict[str, Any]]:
    """Découpe optionnellement les signes en clips MP4 si demandé."""
    if not signs or not os.path.exists(video_path):
        return signs

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    if verbose:
        print(f"Exportation optionnelle de {len(signs)} clips vers '{output_dir}/'...")

    for sign in signs:
        s_f = max(0, sign["start_frame"] - padding_frames)
        e_f = min(total_frames - 1, sign["end_frame"] + padding_frames)
        s_time = round(s_f / fps, 3)
        e_time = round(e_f / fps, 3)

        clip_name = f"sign_{sign['sign_id']:03d}_{s_time}s_to_{e_time}s.mp4"
        out_clip_path = os.path.join(output_dir, clip_name)

        writer = cv2.VideoWriter(out_clip_path, fourcc, fps, (width, height))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)
        for _ in range(s_f, e_f + 1):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
        writer.release()
        sign["clip_path"] = os.path.abspath(out_clip_path)

    cap.release()
    return signs


# =====================================================================
# 5. API PRINCIPALE DE SEGMENTATION
# =====================================================================

def segment_video(
    input_source: Union[Dict[str, Any], str],
    output_json: Optional[str] = None,
    params: Optional[Union[dict, str]] = None,
    use_cache: bool = True,
    fps_override: Optional[float] = None,
    export_clips: bool = False,
    clips_dir: str = "detected_signs",
    padding_frames: int = 5,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Segmente temporellement les signes à partir d'un dict de coordonnées, d'un fichier
    JSON de coordonnées, ou d'un chemin vidéo.

    Par défaut, aucun fichier vidéo .mp4 n'est généré (`export_clips=False`) : la couche
    suivante (`predict.py`) exploite directement le dictionnaire ou le JSON produit.
    """
    # 1. Résolution des coordonnées géométriques via extract.py
    coords_dict = load_coordinates(
        source=input_source,
        require_full_skeleton=False,
        fps_override=fps_override,
        use_cache=use_cache,
        verbose=verbose
    ) # from extract.py

    v_info = coords_dict["video_info"]
    fps = float(v_info["fps"])
    total_frames = int(v_info["total_frames"])
    duration_sec = float(v_info["duration_sec"])

    # 2. Chargement des hyperparamètres
    seg_params = load_segmentation_parameters(params)

    # 3. Calcul cinématique et détection des frontières
    if verbose:
        print(f"Segmentation temporelle : '{v_info['file_name']}' ({total_frames} frames @ {fps:.2f} FPS)...")

    kinematics = compute_kinematics(coords_dict) # from segment.py
    raw_segmentation = detect_sign_boundaries(
        kinematics,
        min_sign_sec=seg_params["min_sign_sec"],
        prominence=seg_params["prominence"],
        velocity_thresh=seg_params["velocity_thresh"],
        signing_space_margin=seg_params["signing_space_margin"],
        gap_max_sec=seg_params["gap_max_sec"],
        valley_rel_depth=seg_params["valley_rel_depth"],
        enable_sub_split=seg_params.get("enable_sub_split", True),
        min_peak_thresh=seg_params["min_peak_thresh"],
        min_split_ratio=seg_params["min_split_ratio"],
        epenthesis_trim_ratio=seg_params["epenthesis_trim_ratio"],
        curvature_weight=seg_params["curvature_weight"]
    )

    signs = raw_segmentation["sign_segments"]
    is_resting = raw_segmentation["is_resting"]
    N = kinematics["N"]

    # 4. Intervalles de repos
    resting_intervals: List[Dict[str, Any]] = []
    in_rest = False
    rest_s = 0
    for i in range(N):
        if is_resting[i] and not in_rest:
            in_rest = True
            rest_s = i
        elif not is_resting[i] and in_rest:
            in_rest = False
            r_dur = round(float((i - rest_s) / fps), 3)
            if r_dur >= 0.10:
                resting_intervals.append({
                    "interval_id": len(resting_intervals) + 1,
                    "start_frame": int(rest_s),
                    "end_frame": int(i),
                    "start_time": round(float(rest_s / fps), 3),
                    "end_time": round(float(i / fps), 3),
                    "duration": r_dur
                })
    if in_rest:
        r_dur = round(float((N - rest_s) / fps), 3)
        if r_dur >= 0.10:
            resting_intervals.append({
                "interval_id": len(resting_intervals) + 1,
                "start_frame": int(rest_s),
                "end_frame": int(N - 1),
                "start_time": round(float(rest_s / fps), 3),
                "end_time": round(float((N - 1) / fps), 3),
                "duration": r_dur
            })

    total_signing_sec = round(sum(s["duration"] for s in signs), 3)
    total_resting_sec = round(sum(r["duration"] for r in resting_intervals), 3)
    signing_ratio = round(float(total_signing_sec / max(1e-4, duration_sec)), 3)
    resting_ratio = round(float(total_resting_sec / max(1e-4, duration_sec)), 3)

    # 5. Découpe optionnelle en clips MP4
    if export_clips and os.path.exists(v_info["file_path"]):
        signs = cut_sign_clips(
            video_path=v_info["file_path"],
            signs=signs,
            output_dir=clips_dir,
            padding_frames=padding_frames,
            verbose=verbose
        )

    result_dict: Dict[str, Any] = {
        "video_info": v_info,
        "summary": {
            "total_signs": len(signs),
            "total_signing_sec": total_signing_sec,
            "signing_ratio": signing_ratio,
            "total_resting_sec": total_resting_sec,
            "resting_ratio": resting_ratio,
            "mean_sign_duration_sec": round(float(total_signing_sec / max(1, len(signs))), 3)
        },
        "parameters": seg_params,
        "signs": signs,
        "resting_intervals": resting_intervals
    }

    if output_json:
        out_dir = os.path.dirname(output_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        if verbose:
            print(f"Segmentation exportée dans : '{output_json}'")

    return result_dict


def load_segmentation(source: Union[Dict[str, Any], str]) -> Dict[str, Any]:
    """Charge un résultat de segmentation depuis un dict ou un fichier JSON."""
    if isinstance(source, dict):
        return source
    if isinstance(source, str) and os.path.exists(source):
        with open(source, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError(f"Source de segmentation invalide ou introuvable : '{source}'")


# =====================================================================
# 6. CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="segment.py - API de segmentation temporelle des signes (SLBD)"
    )
    parser.add_argument("input_source",
                        help="Chemin vers un fichier JSON de coordonnées (extract.py) ou une vidéo (.mp4)")
    parser.add_argument("-o", "--output", default=None,
                        help="Chemin du fichier JSON de sortie (défaut: <nom>_segments.json)")
    parser.add_argument("--stdout", action="store_true",
                        help="Affiche le JSON directement sur stdout")
    parser.add_argument("--no_save", action="store_true",
                        help="Ne sauvegarde pas de fichier JSON sur disque")
    parser.add_argument("--params", default=None,
                        help="Chemin vers un fichier JSON d'hyperparamètres")
    parser.add_argument("--export_clips", action="store_true",
                        help="Optionnel : découpe aussi chaque signe en fichier .mp4 dans --clips_dir")
    parser.add_argument("--clips_dir", default="detected_signs",
                        help="Dossier pour les clips vidéo optionnels (défaut: detected_signs)")
    parser.add_argument("--padding_frames", type=int, default=5,
                        help="Marge de frames pour les clips optionnels (défaut: 5)")
    parser.add_argument("--fps", type=float, default=None,
                        help="Forcer le framerate (FPS)")
    parser.add_argument("--no_cache", action="store_true",
                        help="Désactive l'utilisation du cache de coordonnées")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Mode silencieux")
    args = parser.parse_args()

    if args.no_save or args.stdout:
        target_json = args.output if (args.output and not args.no_save) else None
    else:
        base_name = os.path.splitext(os.path.basename(args.input_source))[0]
        base_name = base_name.replace("_coords", "")
        target_json = args.output or f"{base_name}_segments.json"

    is_verbose = not args.quiet and not args.stdout

    data = segment_video(
        input_source=args.input_source,
        output_json=target_json,
        params=args.params,
        use_cache=not args.no_cache,
        fps_override=args.fps,
        export_clips=args.export_clips,
        clips_dir=args.clips_dir,
        padding_frames=args.padding_frames,
        verbose=is_verbose
    )

    if is_verbose:
        summary = data["summary"]
        v_info = data["video_info"]
        print("\n" + "=" * 70)
        print("BILAN DE SEGMENTATION TEMPORELLE")
        print("=" * 70)
        print(f"Vidéo               : {v_info['file_name']} ({v_info['duration_sec']}s)")
        print(f"Total signes        : {summary['total_signs']}")
        print(f"Temps actif         : {summary['total_signing_sec']}s ({summary['signing_ratio']*100:.1f}%)")
        print(f"Temps de repos      : {summary['total_resting_sec']}s ({summary['resting_ratio']*100:.1f}%)")
        print("-" * 70)
        print(f"{'ID':<6} | {'début':<10} | {'fin':<10} | {'durée':<10} | {'main':<8} | {'énergie'}")
        print("-" * 70)
        for s in data["signs"][:15]:
            print(f"#{s['sign_id']:<5} | {s['start_time']:5.2f}s     | {s['end_time']:5.2f}s     | {s['duration']:4.2f}s      | {s['dominant_hand']:<8} | {s['avg_energy']:.2f}")
        if len(data["signs"]) > 15:
            print(f"... et {len(data['signs']) - 15} autres signes.")
        print("=" * 70)

    if args.stdout:
        print(json.dumps(data, indent=2, ensure_ascii=False, cls=NumpyEncoder))


if __name__ == "__main__":
    main()
