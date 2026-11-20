"""
============================================================
CAPTURE SQUELETTE + VISAGE + BLENDSHAPES AVEC MEDIAPIPE
============================================================

Arborescence attendue :
    projet/
    ├── main.py
    ├── models/
    │   └── holistic_landmarker.task
    └── capture/                 (créé automatiquement)

Données enregistrées :
    - 8 points du corps
    - 21 points main gauche (Normalized)
    - 21 points main droite
    - 41 points du visage (8 bouche, 10 contour)
    - 16 blendshapes faciaux
    - deux bilans independants de depassements int16 (avant/apres cou)

Normalisation :
    origine = milieu des épaules (cou)
    échelle = distance entre les deux épaules
    X/Y = (P - cou) / distance_épaules ; Z corps = Z - Z_cou

Mémoire :
    Les échantillons sont quantifiés en int16 immédiatement.
    Des fichiers temporaires memory-map (sur disque) évitent de
    conserver toute la capture dans la RAM.
    Le résultat final est un NPZ compressé.

IMPORTANT :
    Le modèle .task doit réellement fournir les face blendshapes.
    Si la sortie n'est pas disponible, le programme le signale.
"""

from pathlib import Path
import time
import gc
import os

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR / "models"
MODEL_PATH = MODEL_DIR / "holistic_landmarker.task"

OUTPUT_DIR = SCRIPT_DIR / "capture"
NPZ_PATH = OUTPUT_DIR / "holistic_normalized_neck.npz"
INFO_PATH = OUTPUT_DIR / "holistic_info.txt"

CAMERA_INDEX = 0
WINDOW_NAME = "Holistic - Q pour quitter"

TARGET_FPS = 30
SAMPLE_INTERVAL = 1.0 / TARGET_FPS

# Capacité du stockage temporaire : 1 heure à 30 échantillons/s.
# Augmente cette valeur si tu souhaites enregistrer plus longtemps.
MAX_DURATION_SECONDS = 60 * 60
MAX_SAMPLES = int(MAX_DURATION_SECONDS * TARGET_FPS)

# Quantification des coordonnées normalisées :
# une unité int16 = 1 / 10 000 unité normalisée.
COORD_SCALE = 10_000

# Les blendshapes sont des scores entre 0 et 1.
# 10 000 permet de les stocker en int16 sans perte notable.
BLENDSHAPE_SCALE = 10_000

FACE_DETECTION_CONFIDENCE = 0.5
FACE_LANDMARKS_CONFIDENCE = 0.5
POSE_DETECTION_CONFIDENCE = 0.5
POSE_LANDMARKS_CONFIDENCE = 0.5
HAND_LANDMARKS_CONFIDENCE = 0.5

# True : affiche les points sélectionnés sur la webcam.
SHOW_LANDMARKS = True


# ============================================================
# POINTS À ENREGISTRER
# ============================================================

# 8 points anatomiques du corps.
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

# Ordre unique des 91 points dans le NPZ :
# corps (8), main gauche (21), main droite (21), visage (41).
LANDMARK_NAMES = (
    [f"BODY_{name}" for name in BODY_POINTS.values()]
    + [f"LEFT_HAND_{name}" for name in HAND_POINTS.values()]
    + [f"RIGHT_HAND_{name}" for name in HAND_POINTS.values()]
    + [
        f"FACE_{group}_{index}"
        for group, indices in FACE_GROUPS.items()
        for index in indices
    ]
)

LANDMARK_COUNT = len(LANDMARK_NAMES)
if LANDMARK_COUNT != 85:
    raise RuntimeError(f"85 points attendus, {LANDMARK_COUNT} obtenus.")


# ============================================================
# OUTILS DE COORDONNÉES
# ============================================================

def landmark_xyz(landmark):
    """Retourne x, y, z sous forme float64 pour le calcul."""
    return np.asarray(
        [landmark.x, landmark.y, landmark.z],
        dtype=np.float64
    )


def quantize_int16(values, scale, label, stats=None):
    """Quantifie en int16 ; remplace par 0 les valeurs hors plage.

    stats mémorise les extrema AVANT remplacement et le nombre de valeurs
    hors plage. Les extrema sont exprimés dans l'unité quantifiée (x scale).
    """
    quantized = np.rint(np.asarray(values, dtype=np.float64) * scale)
    limits = np.iinfo(np.int16)

    finite = np.isfinite(quantized)
    if np.any(finite) and stats is not None:
        finite_values = quantized[finite]
        current_min = float(np.min(finite_values))
        current_max = float(np.max(finite_values))
        stats["min"] = min(stats["min"], current_min)
        stats["max"] = max(stats["max"], current_max)

    below = finite & (quantized < limits.min)
    above = finite & (quantized > limits.max)
    invalid = ~finite

    # Statistiques détaillées par landmark.
    if label == "landmarks" and stats is not None:
        for i, point_name in enumerate(LANDMARK_NAMES):
            point_values = quantized[i]
            point_below = below[i]
            point_above = above[i]
            point_finite = finite[i]

            point_stats = stats["per_point"][point_name]

            point_stats["below"] += int(np.count_nonzero(point_below))
            point_stats["above"] += int(np.count_nonzero(point_above))

            if np.any(point_finite):
                point_stats["min"] = min(
                    point_stats["min"],
                    float(np.min(point_values[point_finite]))
                )
                point_stats["max"] = max(
                    point_stats["max"],
                    float(np.max(point_values[point_finite]))
                )

    if stats is not None:
        stats["below"] += int(np.count_nonzero(below))
        stats["above"] += int(np.count_nonzero(above))
        stats["nonfinite"] += int(np.count_nonzero(invalid))

    # Les valeurs trop grandes ou non finies sont mises à zéro pour
    # permettre à la capture de continuer sans dépasser int16.
    quantized[below | above | invalid] = 0
    return quantized.astype(np.int16)


def make_coordinate_stats():
    """Statistiques indépendantes pour un jeu de coordonnées."""
    return {
        "min": float("inf"), "max": float("-inf"),
        "below": 0, "above": 0, "nonfinite": 0,
        "frame_overflows": [],
        "per_point": {
            name: {"below": 0, "above": 0,
                   "min": float("inf"), "max": float("-inf")}
            for name in LANDMARK_NAMES
        },
    }


def update_coordinate_stats(points, present, stats, frame_index):
    """Compte les valeurs hors int16, sans modifier les coordonnées."""
    q = np.rint(np.asarray(points, dtype=np.float64) * COORD_SCALE)
    limits = np.iinfo(np.int16)
    for i, name in enumerate(LANDMARK_NAMES):
        if not present[i]:
            continue
        values = q[i]
        finite = np.isfinite(values)
        below = finite & (values < limits.min)
        above = finite & (values > limits.max)
        stats["below"] += int(np.count_nonzero(below))
        stats["above"] += int(np.count_nonzero(above))
        stats["nonfinite"] += int(np.count_nonzero(~finite))
        for axis_index, axis_name in enumerate(("X", "Y", "Z")):
            if below[axis_index] or above[axis_index]:
                stats["frame_overflows"].append(
                    (frame_index, name, axis_name, float(points[i, axis_index]))
                )
        item = stats["per_point"][name]
        item["below"] += int(np.count_nonzero(below))
        item["above"] += int(np.count_nonzero(above))
        if np.any(finite):
            minimum = float(np.min(values[finite]))
            maximum = float(np.max(values[finite]))
            stats["min"] = min(stats["min"], minimum)
            stats["max"] = max(stats["max"], maximum)
            item["min"] = min(item["min"], minimum)
            item["max"] = max(item["max"], maximum)


def print_coordinate_stats(title, stats):
    """Affiche un bilan distinct, en unités normalisées."""
    limits = np.iinfo(np.int16)
    print("\n" + "=" * 60)
    print("DÉPASSEMENTS INT16 : " + title)
    print("=" * 60)
    print(f"Plage int16 : [{limits.min}, {limits.max}] "
          f"soit [{limits.min / COORD_SCALE:.4f}, {limits.max / COORD_SCALE:.4f}]")
    if stats["min"] != float("inf"):
        print(f"Minimum observé : {stats['min'] / COORD_SCALE:.5f}")
        print(f"Maximum observé : {stats['max'] / COORD_SCALE:.5f}")
    else:
        print("Aucune coordonnée valide mesurée.")
    print(f"Dépassements inférieurs : {stats['below']}")
    print(f"Dépassements supérieurs : {stats['above']}")
    print(f"Total dépassements : {stats['below'] + stats['above']}")
    print(f"Coordonnées non finies : {stats['nonfinite']}")
    print("DÉPASSEMENTS PAR POINT :")
    any_overflow = False
    for name, item in stats["per_point"].items():
        total = item["below"] + item["above"]
        if total:
            any_overflow = True
            print(f"  {name}: {total} "
                  f"(inférieurs: {item['below']}, supérieurs: {item['above']}) "
                  f"| min: {item['min'] / COORD_SCALE:.5f} "
                  f"| max: {item['max'] / COORD_SCALE:.5f}")
    if not any_overflow:
        print("  Aucun dépassement.")
    print("\nFRAMES AVEC DÉPASSEMENT (numérotation à partir de 0) :")
    if stats["frame_overflows"]:
        for frame_index, point_name, axis, value in stats["frame_overflows"]:
            print(f"  Frame {frame_index} | {point_name} | {axis} = {value:.5f}")
        frames = sorted({item[0] for item in stats["frame_overflows"]})
        print(f"Frames concernées ({len(frames)}) : {frames}")
    else:
        print("  Aucune frame concernée.")


def build_landmark_sample(result):
    """91 points MediaPipe Normalized : X/Y ramenés au cou et mis à l'échelle,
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

    # Visage (50:91) : Z brut, sans conversion de repère non justifiée.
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


# ============================================================
# AFFICHAGE
# ============================================================

def draw_point(frame, landmark, radius=3):
    height, width = frame.shape[:2]
    x = int(np.clip(landmark.x * width, 0, width - 1))
    y = int(np.clip(landmark.y * height, 0, height - 1))
    cv2.circle(frame, (x, y), radius, (0, 255, 0), -1)


def draw_selected_points(frame, result):
    if result.pose_landmarks:
        pose = result.pose_landmarks
        for index in BODY_POINTS:
            if index < len(pose):
                draw_point(frame, pose[index], 5)

        # Bras et ligne des épaules.
        connections = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]
        h, w = frame.shape[:2]
        for a, b in connections:
            if max(a, b) < len(pose):
                pa, pb = pose[a], pose[b]
                cv2.line(
                    frame,
                    (int(pa.x * w), int(pa.y * h)),
                    (int(pb.x * w), int(pb.y * h)),
                    (0, 200, 255),
                    2,
                )

    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
        if hand:
            for landmark in hand:
                draw_point(frame, landmark, 3)

    face = result.face_landmarks
    if face:
        for index in FACE_INDICES:
            if index < len(face):
                draw_point(frame, face[index], 2)


# ============================================================
# SAUVEGARDE ET MÉTADONNÉES
# ============================================================

def write_info(sample_count, elapsed_seconds, blendshapes_available):
    actual_fps = (
        sample_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
    )

    with open(INFO_PATH, "w", encoding="utf-8") as file:
        file.write("INFORMATIONS SUR LA CAPTURE HOLISTIC\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Nombre d'échantillons : {sample_count}\n")
        file.write(f"Durée de capture (s) : {elapsed_seconds:.3f}\n")
        file.write(f"FPS cible : {TARGET_FPS}\n")
        file.write(f"FPS moyen d'échantillonnage : {actual_fps:.3f}\n\n")

        file.write("NORMALISATION\n")
        file.write("-" * 60 + "\n")
        file.write("Toutes les coordonnées sont issues des landmarks normalisés.\n")
        file.write("Origine : milieu entre épaule gauche et épaule droite (cou).\n")
        file.write("Échelle X/Y uniquement : distance euclidienne 3D entre les épaules.\n")
        file.write("X/Y : (coordonnée - cou) / distance_épaules.\n")
        file.write("Z corps : z_pose - z_cou (sans division).\n")
        file.write("Z main gauche : z_main + z_pose_poignet_gauche - z_cou.\n")
        file.write("Z main droite : z_main + z_pose_poignet_droit - z_cou.\n")
        file.write("Z visage : Z MediaPipe brut (repère distinct, non recentré).\n")
        file.write("Le point cou n'est pas stocké comme landmark.\n\n")

        file.write("VISAGE : 8 points de bouche (haut, bas, coins) et 10 points de contour.\n")
        file.write("LANDMARKS\n")
        file.write("-" * 60 + "\n")
        file.write(f"Nombre de points par échantillon : {LANDMARK_COUNT}\n")
        file.write(f"Dimensions de landmarks_q : ({sample_count}, {LANDMARK_COUNT}, 3)\n")
        file.write("Type : int16\n")
        file.write(f"Échelle : {COORD_SCALE}\n")
        file.write("Pour retrouver les coordonnées : valeur_int16 / échelle.\n")
        file.write("Pas de quantification : 0.0001 unité normalisée.\n")
        file.write("Ordre des points :\n")
        for index, name in enumerate(LANDMARK_NAMES):
            file.write(f"  {index:02d} : {name}\n")

        file.write("\nBLENDSHAPES\n")
        file.write("-" * 60 + "\n")
        file.write(f"Disponibles dans le modèle : {blendshapes_available}\n")
        file.write(f"Nombre de coefficients : {len(BLENDSHAPE_NAMES)}\n")
        file.write(f"Dimensions de blendshapes_q : ({sample_count}, {len(BLENDSHAPE_NAMES)})\n")
        file.write("Type : int16\n")
        file.write(f"Échelle : {BLENDSHAPE_SCALE}\n")
        file.write("Pour retrouver les scores : valeur_int16 / échelle.\n")
        file.write("Les blendshapes sont des scores, pas des coordonnées spatiales.\n")
        for index, name in enumerate(BLENDSHAPE_NAMES):
            file.write(f"  {index:02d} : {name}\n")

        file.write("\nSTOCKAGE / MÉMOIRE\n")
        file.write("-" * 60 + "\n")
        file.write("Les échantillons sont quantifiés en int16 pendant la capture.\n")
        file.write("Le tampon temporaire est un fichier memory-map sur disque.\n")
        file.write("Le fichier final est un NPZ compressé.\n")
        file.write("Les cases de landmarks non détectés restent à zéro.\n")
        file.write("Deux bilans de dépassements int16 sont affichés dans le terminal :\n")
        file.write("1. Coordonnées Normalized brutes, avant normalisation par le cou.\n")
        file.write("2. Coordonnées Normalized ramenées au cou.\n")
        file.write("Seul le second jeu de coordonnées est sauvegardé.\n")
        file.write("Attention : Z du visage non comparable directement au Z corps/mains.\n")


def save_final_npz(landmark_map, blendshape_map, sample_count):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Les slices restent des vues memory-map ; on évite de reconstruire
    # une énorme liste Python d'échantillons.
    landmarks = landmark_map[:sample_count]
    blendshapes = blendshape_map[:sample_count]

    np.savez_compressed(
        NPZ_PATH,
        landmarks_q=landmarks,
        blendshapes_q=blendshapes,
    )



# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    if not MODEL_PATH.is_file():
        task_files = sorted(p.name for p in MODEL_DIR.glob("*.task")) if MODEL_DIR.is_dir() else []
        details = (
            "Fichiers .task trouvés dans models : " + ", ".join(task_files)
            if task_files else "Aucun fichier .task trouvé dans le dossier models."
        )
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}\n"
            f"Dossier du script : {SCRIPT_DIR}\n"
            f"{details}\n"
            "Vérifie que le nom est exactement holistic_landmarker.task "
            "et que le fichier est dans le dossier models situé à côté de main_holistic.py."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fichiers temporaires memory-map : la grande capacité est sur disque,
    # pas dans une liste de tableaux conservés en RAM.
    temp_landmarks = OUTPUT_DIR / "_landmarks_buffer.npy"
    temp_blendshapes = OUTPUT_DIR / "_blendshapes_buffer.npy"
    temp_paths = (temp_landmarks, temp_blendshapes)

    landmark_map = np.lib.format.open_memmap(
        temp_landmarks,
        mode="w+",
        dtype=np.int16,
        shape=(MAX_SAMPLES, LANDMARK_COUNT, 3),
    )
    blendshape_map = np.lib.format.open_memmap(
        temp_blendshapes,
        mode="w+",
        dtype=np.int16,
        shape=(MAX_SAMPLES, len(BLENDSHAPE_NAMES)),
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        for array in (landmark_map, blendshape_map):
            array._mmap.close()
        for path in temp_paths:
            path.unlink(missing_ok=True)
        raise RuntimeError("Impossible d'ouvrir la webcam.")

    # Demande à la webcam de fonctionner à 30 FPS lorsque c'est possible.
    camera.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    options = vision.HolisticLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=FACE_DETECTION_CONFIDENCE,
        min_face_landmarks_confidence=FACE_LANDMARKS_CONFIDENCE,
        min_pose_detection_confidence=POSE_DETECTION_CONFIDENCE,
        min_pose_landmarks_confidence=POSE_LANDMARKS_CONFIDENCE,
        min_hand_landmarks_confidence=HAND_LANDMARKS_CONFIDENCE,
        output_face_blendshapes=True,
        output_segmentation_mask=False,
    )

    detector = None
    sample_count = 0
    raw_stats = make_coordinate_stats()
    neck_stats = make_coordinate_stats()

    blendshapes_available = False
    start_time = time.perf_counter()
    next_sample_time = 0.0
    last_timestamp_ms = -1

    try:
        detector = vision.HolisticLandmarker.create_from_options(options)

        while True:
            success, frame = camera.read()
            if not success:
                print("Impossible de lire une image de la webcam.")
                break

            elapsed = time.perf_counter() - start_time

            # Timestamp strictement croissant pour VIDEO.
            timestamp_ms = max(int(elapsed * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            result = detector.detect_for_video(mp_image, timestamp_ms)

            if SHOW_LANDMARKS:
                draw_selected_points(frame, result)

            # Échantillonnage à 30 Hz au maximum.
            if elapsed >= next_sample_time:
                if sample_count >= MAX_SAMPLES:
                    print("Capacité maximale atteinte. Fin de la capture.")
                    break

                sample = build_landmark_sample(result)

                # On n'enregistre un échantillon que si le corps et
                # les deux épaules ont permis de calculer l'origine/échelle.
                if sample is not None:
                    raw_points, neck_points, present = sample
                    # Bilan 1 : valeurs Normalized brutes, AVANT cou.
                    update_coordinate_stats(raw_points, present, raw_stats, sample_count)
                    # Bilan 2 : valeurs Normalized ramenées au cou.
                    update_coordinate_stats(neck_points, present, neck_stats, sample_count)
                    # Seules les coordonnées ramenées au cou sont sauvegardées.
                    landmark_map[sample_count] = quantize_int16(
                        neck_points, COORD_SCALE, "landmarks"
                    )

                    blend_values = extract_blendshapes(result)

                    if blend_values is not None:
                        blendshapes_available = True
                        blendshape_row = quantize_int16(
                            blend_values,
                            BLENDSHAPE_SCALE,
                            "blendshapes",
                        )
                    else:
                        blendshape_row = np.zeros(
                            len(BLENDSHAPE_NAMES), dtype=np.int16
                        )

                    blendshape_map[sample_count] = blendshape_row
                    sample_count += 1

                # Recale le prochain échantillon sans accumuler de retard.
                next_sample_time += SAMPLE_INTERVAL
                if next_sample_time <= elapsed:
                    next_sample_time = elapsed + SAMPLE_INTERVAL

            cv2.putText(
                frame,
                f"Samples: {sample_count} / {MAX_SAMPLES}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Target FPS: {TARGET_FPS}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Q = quitter",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

            cv2.imshow(WINDOW_NAME, frame)

            # Libération des références aux images de cette itération.
            del result, mp_image, rgb_frame, frame

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

        if detector is not None:
            detector.close()

        # Force l'écriture des tampons memory-map avant la compression.
        landmark_map.flush()
        blendshape_map.flush()

    elapsed_seconds = time.perf_counter() - start_time

    # Fermer explicitement les memmaps avant leur suppression (Windows).
    for array in (landmark_map, blendshape_map):
        array._mmap.close()
    del landmark_map, blendshape_map
    gc.collect()

    landmark_map = np.load(temp_landmarks, mmap_mode="r")
    blendshape_map = np.load(temp_blendshapes, mmap_mode="r")
    try:
        save_final_npz(landmark_map, blendshape_map, sample_count)
        write_info(sample_count, elapsed_seconds, blendshapes_available)
    finally:
        for array in (landmark_map, blendshape_map):
            array._mmap.close()
        del landmark_map, blendshape_map
        gc.collect()

    for path in temp_paths:
        path.unlink(missing_ok=True)

    print("\n" + "=" * 60)
    print("CAPTURE TERMINÉE")
    print("=" * 60)
    print(f"Échantillons enregistrés : {sample_count}")
    print(f"Durée : {elapsed_seconds:.2f} s")
    print(f"FPS moyen des échantillons : "
          f"{sample_count / elapsed_seconds if elapsed_seconds else 0:.2f}")
    print(f"Blendshapes disponibles : {blendshapes_available}")
    print_coordinate_stats("AVANT NORMALISATION PAR RAPPORT AU COU (Normalized brut)", raw_stats)
    print_coordinate_stats("APRÈS TRANSFORMATION (X/Y NORMALISÉS, Z CORPS/MAINS CENTRÉ AU COU, Z VISAGE BRUT)", neck_stats)
    print(f"Fichier de données Normalized : {NPZ_PATH}")
    print(f"Fichier d'informations : {INFO_PATH}")
    print("=" * 60)

    if not blendshapes_available:
        print(
            "\nATTENTION : aucune sortie blendshape n'a été reçue du modèle. "
            "Le tableau blendshapes_q contient des zéros. "
            "Vérifie que ton fichier holistic_landmarker.task prend en charge "
            "les face blendshapes."
        )


if __name__ == "__main__":
    main()
