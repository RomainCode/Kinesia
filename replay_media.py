import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# --- Paramètres d'affichage ---
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 800

# Connexions MediaPipe (21 articulations de la main)
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Pouce
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Majeur
    (9, 13), (13, 14), (14, 15), (15, 16),   # Annulaire
    (13, 17), (17, 18), (18, 19), (19, 20),  # Auriculaire
    (0, 17),                                 # Base de la paume
]


def _normalize_hand_points(hand_raw: Any) -> Optional[List[float]]:
    """
    Convertit une main au format liste plate [x0, y0, z0, ...] (63 valeurs)
    ou liste de triplets [[x, y, z], ...] (21 points) en liste plate de 63 floats.
    Retourne None si la main est absente ou entièrement nulle.
    """
    if not hand_raw or not isinstance(hand_raw, list):
        return None

    if isinstance(hand_raw[0], (list, tuple)):
        flat: List[float] = []
        for pt in hand_raw:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                return None
            x = float(pt[0])
            y = float(pt[1])
            z = float(pt[2]) if len(pt) >= 3 else 0.0
            flat.extend([x, y, z])
    else:
        try:
            flat = [float(v) for v in hand_raw]
        except (TypeError, ValueError):
            return None

    if len(flat) < 63:
        return None
    flat = flat[:63]

    # Ignore une main non détectée (tous les points à 0.0)
    if all(abs(v) < 1e-9 for v in flat):
        return None
    return flat


def normalize_frames_from_json(data: Any) -> List[Dict[str, Any]]:
    """
    Standardise les différents formats JSON du projet vers une liste de frames :
    [{"timestamp_ms": int, "left_hand": [...63 floats...] | None, "right_hand": [...63 floats...] | None}, ...]

    Formats pris en charge :
    1. Dict {"frames": [{"timestamp_ms": ..., "left_hand": ..., "right_hand": ...}]}
    2. Liste [{"timestamp_ms": ..., "landmarks": {"left_hand": [[x,y,z], ...], "right_hand": ...}}]
       (format généré par sign_language_record.json / sign_video_landmarks.json)
    3. Dict issu d'extract.py {"video_info": {"fps": ...}, "features_225": [[...225 floats...], ...]}
    """
    normalized: List[Dict[str, Any]] = []

    # Format 3 : sortie JSON d'extract.py
    if isinstance(data, dict) and "features_225" in data and isinstance(data["features_225"], list):
        fps = float(data.get("video_info", {}).get("fps", 25.0) or 25.0)
        dt_ms = 1000.0 / max(1.0, fps)
        for idx, vec in enumerate(data["features_225"]):
            if not isinstance(vec, list) or len(vec) < 225:
                continue
            normalized.append({
                "timestamp_ms": int(round(idx * dt_ms)),
                "left_hand": _normalize_hand_points(vec[99:162]),
                "right_hand": _normalize_hand_points(vec[162:225]),
            })
        return normalized

    # Format 1 ou 2
    if isinstance(data, dict):
        raw_frames = data.get("frames")
        if not isinstance(raw_frames, list):
            return []
    elif isinstance(data, list):
        raw_frames = data
    else:
        return []

    for idx, frame in enumerate(raw_frames):
        if not isinstance(frame, dict):
            continue
        landmarks = frame.get("landmarks") if isinstance(frame.get("landmarks"), dict) else frame
        lh = _normalize_hand_points(landmarks.get("left_hand"))
        rh = _normalize_hand_points(landmarks.get("right_hand"))
        ts = frame.get("timestamp_ms")
        if ts is None:
            ts = idx * 40
        normalized.append({
            "timestamp_ms": int(round(float(ts))),
            "left_hand": lh,
            "right_hand": rh,
        })

    return normalized


def find_latest_replayable_json(directory: str = ".") -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Sélectionne le fichier *.json le plus récent contenant des frames rejouables."""
    candidates = sorted(
        glob.glob(os.path.join(directory, "*.json")),
        key=os.path.getctime,
        reverse=True,
    )
    fallback: Optional[Tuple[str, List[Dict[str, Any]]]] = None
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            frames = normalize_frames_from_json(data)
        except Exception:
            continue
        if not frames:
            continue
        has_hands = any(fr.get("left_hand") or fr.get("right_hand") for fr in frames)
        if has_hands:
            return path, frames
        if fallback is None:
            fallback = (path, frames)
    return fallback


def calculate_auto_framing(frames: List[Dict[str, Any]]) -> Tuple[int, int, float]:
    """Calcule le zoom et l'ancrage dynamiques pour que le mouvement rentre toujours dans l'écran."""
    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    found = False

    for frame in frames:
        for key in ("left_hand", "right_hand"):
            hand = _normalize_hand_points(frame.get(key))
            if hand:
                for i in range(0, len(hand), 3):
                    x, y = hand[i], hand[i + 1]
                    found = True
                    min_x = min(min_x, x)
                    max_x = max(max_x, x)
                    min_y = min(min_y, y)
                    max_y = max(max_y, y)

    if not found:
        return WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2, 1.0

    # Ratio standard 4:3 (800 x 600)
    range_x = (max_x - min_x) * 800.0
    range_y = (max_y - min_y) * 600.0

    # Zoom pour faire tenir tout le mouvement dans 600 pixels (marge de confort)
    max_range = max(range_x, range_y)
    if max_range <= 1e-6:
        max_range = 1.0
    zoom = min(600.0 / max_range, 3.0)

    mid_x = ((min_x + max_x) / 2.0) * 800.0
    mid_y = ((min_y + max_y) / 2.0) * 600.0

    anchor_x = int(round((WINDOW_WIDTH / 2.0) - (mid_x * zoom)))
    anchor_y = int(round((WINDOW_HEIGHT / 2.0) - (mid_y * zoom)))

    return anchor_x, anchor_y, zoom


def draw_hand(hand_points: Any, img: np.ndarray, color: Tuple[int, int, int], anchor_x: int, anchor_y: int, zoom: float) -> None:
    """Dessine une main à partir de ses points normalisés sur l'image."""
    flat = _normalize_hand_points(hand_points)
    if not flat:
        return

    pts_px: List[Tuple[int, int]] = []
    for i in range(0, len(flat), 3):
        x, y = flat[i], flat[i + 1]
        x_px = anchor_x + int(round(x * 800.0 * zoom))
        y_px = anchor_y + int(round(y * 600.0 * zoom))
        pts_px.append((x_px, y_px))

    if len(pts_px) < 21:
        return

    for edge in HAND_EDGES:
        cv2.line(img, pts_px[edge[0]], pts_px[edge[1]], color, 3)

    for pt in pts_px:
        cv2.circle(img, pt, 5, (255, 255, 255), -1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="replay_media.py - Relecture OpenCV 2D des landmarks de mains depuis un fichier JSON."
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        default=None,
        help="Chemin vers un fichier JSON de landmarks (sélectionne automatiquement le plus récent valide si omis)",
    )
    args = parser.parse_args()

    if args.json_file:
        latest_file = args.json_file
        if not os.path.exists(latest_file):
            print(f"Erreur : Le fichier '{latest_file}' est introuvable.")
            return
        with open(latest_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        frames = normalize_frames_from_json(data)
    else:
        found = find_latest_replayable_json(".")
        if not found:
            print("Erreur : Aucun fichier JSON de landmarks valide trouvé dans le dossier actuel.")
            print("Usage : python replay_media.py <nom_du_fichier.json>")
            return
        latest_file, frames = found
        print("Sélection automatique du fichier JSON de landmarks le plus récent...")

    print(f"Lecture du fichier : {latest_file}")
    if not frames:
        print("Erreur : Le fichier JSON ne contient aucune frame de landmarks exploitable.")
        return

    print(f"Nombre d'images à rejouer : {len(frames)}")

    anchor_x, anchor_y, zoom = calculate_auto_framing(frames)
    cv2.namedWindow("Replay LSF", cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            prev_time = frames[0]["timestamp_ms"]

            for frame in frames:
                img = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)

                # Repère d'ancrage (origine normalisée)
                cv2.circle(img, (anchor_x, anchor_y), 8, (0, 255, 255), -1)
                cv2.putText(
                    img,
                    "Origine (0,0,0)",
                    (anchor_x + 15, anchor_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                draw_hand(frame.get("left_hand"), img, (0, 255, 0), anchor_x, anchor_y, zoom)
                draw_hand(frame.get("right_hand"), img, (0, 165, 255), anchor_x, anchor_y, zoom)

                cv2.imshow("Replay LSF", img)

                current_time = frame["timestamp_ms"]
                delay = int(current_time - prev_time)
                if delay <= 0:
                    delay = 1
                elif delay > 1000:
                    delay = 1000

                prev_time = current_time

                if cv2.waitKey(delay) & 0xFF == ord("q"):
                    return

            if cv2.waitKey(1000) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
