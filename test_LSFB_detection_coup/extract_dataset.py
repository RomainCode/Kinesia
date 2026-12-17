"""Extraction autonome des vidéos LSFB vers NPZ, sans temps réel."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "holistic_landmarker.task"
DATASET = ROOT / "dataset_LSFB"
SCALE = 10000

BODY_POINTS = {
    11: "LEFT_SHOULDER",
    12: "RIGHT_SHOULDER",
    13: "LEFT_ELBOW",
    14: "RIGHT_ELBOW",
    15: "LEFT_WRIST",
    16: "RIGHT_WRIST",
    23: "LEFT_HIP",
    24: "RIGHT_HIP",
}

# Les 21 points de chaque main.
HAND_POINTS = {
    0: "WRIST",
    1: "THUMB_CMC",
    2: "THUMB_MCP",
    3: "THUMB_IP",
    4: "THUMB_TIP",
    5: "INDEX_FINGER_MCP",
    6: "INDEX_FINGER_PIP",
    7: "INDEX_FINGER_DIP",
    8: "INDEX_FINGER_TIP",
    9: "MIDDLE_FINGER_MCP",
    10: "MIDDLE_FINGER_PIP",
    11: "MIDDLE_FINGER_DIP",
    12: "MIDDLE_FINGER_TIP",
    13: "RING_FINGER_MCP",
    14: "RING_FINGER_PIP",
    15: "RING_FINGER_DIP",
    16: "RING_FINGER_TIP",
    17: "PINKY_MCP",
    18: "PINKY_PIP",
    19: "PINKY_DIP",
    20: "PINKY_TIP",
}

# Sélection du visage : lèvres réparties sur les deux lèvres,
# et contour du visage (front, tempes, joues, mâchoire, menton).
FACE_GROUPS = {
    "NOSE": [1, 4, 5],
    "LEFT_EYE": [33, 133, 159, 145],
    "RIGHT_EYE": [362, 263, 386, 374],
    "LEFT_EYEBROW": [70, 105, 107],
    "RIGHT_EYEBROW": [336, 334, 300],

    "MOUTH": [61, 40, 0, 270, 291, 321, 17, 91],

    "FACE_CONTOUR": [
        10, 67, 109, 338, 297,  # Haut du front : 5 points
        234,                     # Joue gauche
        172,                     # Mâchoire gauche : 1 point
        152,                     # Menton
        397,                     # Mâchoire droite : 1 point
        454                      # Joue droite
    ],
}
FACE_INDICES = list(dict.fromkeys(
    index for group in FACE_GROUPS.values() for index in group
))
FACE_POINT_COUNT = sum(len(indices) for indices in FACE_GROUPS.values())
if len(FACE_INDICES) != FACE_POINT_COUNT:
    raise RuntimeError("Un indice facial apparaît dans plusieurs groupes.")

# 16 blendshapes retenus dans le code SkeletonDetector.
BLENDSHAPE_NAMES = [
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "jawOpen",
    "mouthPucker",
    "mouthFunnel",
]

LANDMARK_COUNT = len(BODY_POINTS) + 2 * len(HAND_POINTS) + len(FACE_INDICES)
assert LANDMARK_COUNT == 85 and len(BLENDSHAPE_NAMES) == 16

def landmark_xyz(landmark):
    return np.asarray([landmark.x, landmark.y, landmark.z], dtype=np.float64)

def quantize_int16(values):
    q = np.rint(np.asarray(values, dtype=np.float64) * SCALE)
    limits = np.iinfo(np.int16)
    q[~np.isfinite(q) | (q < limits.min) | (q > limits.max)] = 0
    return q.astype(np.int16)

def build_landmark_sample(result):
    """85 points MediaPipe Normalized : X/Y ramenés au cou et mis à l'échelle,
    Z du corps et des mains translaté vers le cou, sans division.
    Le Z du visage reste brut : son origine est différente.
    """
    raw = np.zeros((LANDMARK_COUNT, 3), dtype=np.float64)
    present = np.zeros(LANDMARK_COUNT, dtype=bool)

    pose = result.pose_landmarks
    if not pose or len(pose) <= max(BODY_POINTS):
        return None

    left_shoulder = landmark_xyz(pose[11])
    right_shoulder = landmark_xyz(pose[12])
    shoulder_distance = np.linalg.norm(left_shoulder - right_shoulder)
    if not np.isfinite(shoulder_distance) or shoulder_distance < 1e-6:
        return None

    neck = (left_shoulder + right_shoulder) / 2.0
    left_wrist_z = float(pose[15].z)
    right_wrist_z = float(pose[16].z)

    offset = 0
    sources = (
        (pose, BODY_POINTS),
        (result.left_hand_landmarks, HAND_POINTS),
        (result.right_hand_landmarks, HAND_POINTS),
        (result.face_landmarks, FACE_INDICES),
    )
    for landmarks, indices in sources:
        for index in indices:
            if landmarks and index < len(landmarks):
                raw[offset] = landmark_xyz(landmarks[index])
                present[offset] = True
            offset += 1

    normalized_neck = np.zeros_like(raw)
    normalized_neck[present, :2] = (
        raw[present, :2] - neck[:2]
    ) / shoulder_distance

    # Corps (indices 0:8) : profondeur relative au milieu des épaules.
    normalized_neck[:8, 2] = raw[:8, 2] - neck[2]

    # Main gauche (8:29) : Z main relatif au poignet, translaté
    # vers le Z du poignet de Pose, puis recentré au cou.
    normalized_neck[8:29, 2] = raw[8:29, 2] + left_wrist_z - neck[2]

    # Main droite (29:50) : même principe avec le poignet droit.
    normalized_neck[29:50, 2] = raw[29:50, 2] + right_wrist_z - neck[2]

    # Visage (50:85) : Z brut, sans conversion de repère non justifiée.
    normalized_neck[50:, 2] = raw[50:, 2]

    # Ne jamais fabriquer de coordonnées pour les points absents.
    normalized_neck[~present] = 0.0
    return raw, normalized_neck, present


def extract_blendshapes(result):
    """
    Extrait les 16 blendshapes demandés.
    Compatible avec une liste de Category ou de Classifications.
    Retourne None si aucun des 16 blendshapes n'est trouvé.
    """
    face_blendshapes = getattr(result, "face_blendshapes", None)

    if not face_blendshapes:
        return None

    score_by_name = {}

    # On parcourt toutes les sorties, pas seulement la première.
    for item in face_blendshapes:

        # Cas 1 : item est directement un Category.
        if hasattr(item, "category_name"):
            categories = [item]

        # Cas 2 : item contient une liste de catégories.
        elif hasattr(item, "categories"):
            categories = item.categories

        else:
            try:
                categories = list(item)
            except TypeError:
                categories = [item]

        for category in categories:
            name = getattr(category, "category_name", None)

            if not name:
                name = getattr(category, "display_name", None)

            score = getattr(category, "score", None)

            if name and score is not None:
                score_by_name[name] = float(score)

    # Vérifie qu'au moins un blendshape demandé a été trouvé.
    if not any(name in score_by_name for name in BLENDSHAPE_NAMES):
        return None

    values = np.zeros(len(BLENDSHAPE_NAMES), dtype=np.float64)

    for i, name in enumerate(BLENDSHAPE_NAMES):
        values[i] = score_by_name.get(name, 0.0)

    return values



def extract_video(video, output, model):
    cap = cv2.VideoCapture(str(video))
    points, blends = [], []
    try:
        if not cap.isOpened():
            raise OSError(f"Impossible de lire {video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("FPS invalide")
        options = vision.HolisticLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_face_landmarks_confidence=0.5,
            min_pose_detection_confidence=0.5,
            min_pose_landmarks_confidence=0.5,
            min_hand_landmarks_confidence=0.5,
            output_face_blendshapes=True,
            output_segmentation_mask=False,
        )
        last_ts = -1
        # Un nouveau détecteur par vidéo : aucun suivi entre deux clips.
        with vision.HolisticLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = max(last_ts + 1, round(len(points) * 1000 / fps))
                last_ts = ts
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, ts)
                sample = build_landmark_sample(result)
                b = extract_blendshapes(result)
                points.append(quantize_int16(sample[1]) if sample is not None
                              else np.zeros((85, 3), dtype=np.int16))
                blends.append(quantize_int16(b) if b is not None
                              else np.zeros(16, dtype=np.int16))
    finally:
        cap.release()
    n = len(points)
    if n == 0 or (expected > 0 and n != expected):
        raise ValueError(f"Lecture incomplete : {n}/{expected} images")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, landmarks_q=np.stack(points), blendshapes_q=np.stack(blends))
    tmp.replace(output)
    print(f"{video.parent.name} | {n} images | {fps:g} FPS | {output.name}")
    if not any(np.any(b) for b in blends):
        print("  Attention : aucun score de blendshape non nul.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--model', type=Path, default=MODEL_PATH)
    parser.add_argument('--limit-per-word', type=int, default=0)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.limit_per_word < 0:
        parser.error('Limite negative')
    if not args.model.is_file():
        parser.error(f'Modele absent : {args.model}')
    source = args.dataset / 'videos'
    videos = sorted(source.rglob('*.mp4'))
    if not videos:
        parser.error(f'Aucune video dans {source}')
    counts = {}
    errors = 0
    for video in videos:
        word = video.parent.name
        if args.limit_per_word and counts.get(word, 0) >= args.limit_per_word:
            continue
        counts[word] = counts.get(word, 0) + 1
        output = args.dataset / 'captures_npz' / video.relative_to(source).with_suffix('.npz')
        if output.exists() and not args.force:
            print(f'Deja extrait : {output.name}')
            continue
        try:
            extract_video(video, output, args.model)
        except Exception as exc:
            errors += 1
            print(f'Erreur : {video.name} : {exc}')
    if errors:
        raise SystemExit(f'Extraction terminee avec {errors} erreur(s).')
    print('Extraction terminee.')


if __name__ == '__main__':
    main()
