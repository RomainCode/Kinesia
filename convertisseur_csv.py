
import csv
from pathlib import Path
import numpy as np

# ==========================
# CONFIGURATION
# ==========================

nom_fichier = "holistic_normalized_neck"  # À modifier

DOSSIER = Path(__file__).resolve().parent / "capture"
NPZ_PATH = DOSSIER / (nom_fichier + ".npz")
CSV_PATH = DOSSIER / (nom_fichier + ".csv")

COORD_SCALE = 10000

# Noms des points du corps
BODY_NAMES = [
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_HIP", "RIGHT_HIP"
]

HAND_NAMES = [
    "WRIST", "THUMB_CMC", "THUMB_MCP",
    "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP",
    "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP",
    "PINKY_DIP", "PINKY_TIP"
]

FACE_GROUPS = {
    "NOSE": [1, 4, 5, 45, 275],
    "LEFT_EYE": [33, 133, 159, 145],
    "RIGHT_EYE": [362, 263, 386, 374],
    "LEFT_EYEBROW": [70, 63, 105, 66, 107],
    "RIGHT_EYEBROW": [336, 296, 334, 293, 300],
    "MOUTH": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
}

NOMS_84 = (
    [f"BODY_{name}" for name in BODY_NAMES]
    + [f"LEFT_HAND_{name}" for name in HAND_NAMES]
    + [f"RIGHT_HAND_{name}" for name in HAND_NAMES]
    + [
        f"FACE_{group}_{i}"
        for group, indices in FACE_GROUPS.items()
        for i in indices
    ]
)

# ==========================
# LECTURE DU NPZ
# ==========================

with np.load(NPZ_PATH) as data:

    print("Variables disponibles :", data.files)

    # Détection des coordonnées
    if "landmarks_world" in data:
        points = data["landmarks_world"]

    elif "landmarks_q" in data:
        points = data["landmarks_q"].astype(np.float32) / COORD_SCALE

    elif "landmarks" in data:
        points = data["landmarks"]

    else:
        raise ValueError(
            "Aucun tableau de coordonnées reconnu dans ce NPZ."
        )

    # Vérification des dimensions
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(
            f"Dimensions inattendues : {points.shape}"
        )

    nb_frames, nb_points, _ = points.shape

    # Masque de présence
    if "landmark_mask" in data:
        mask = data["landmark_mask"].astype(bool)
    else:
        mask = np.ones((nb_frames, nb_points), dtype=bool)

    # Masque de validité des coordonnées
    if "coordinate_valid_mask" in data:
        valid_mask = data["coordinate_valid_mask"].astype(bool)
    else:
        valid_mask = np.ones(points.shape, dtype=bool)

    # Noms des points
    if "landmark_names" in data:
        noms = [str(n) for n in data["landmark_names"]]

    elif nb_points == 84:
        noms = NOMS_84

    elif nb_points == 21:
        noms = [f"LEFT_HAND_{name}" for name in HAND_NAMES]

    else:
        noms = [f"POINT_{i}" for i in range(nb_points)]

    # ==========================
    # EXPORT CSV
    # ==========================

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fichier:
        writer = csv.writer(fichier, delimiter=",")

        writer.writerow([
            "frame", "point", "present", "x", "y", "z"
        ])

        for frame in range(nb_frames):
            for i in range(nb_points):

                present = bool(mask[frame, i])

                coordonnees = []

                for axe in range(3):
                    valeur = points[frame, i, axe]

                    if (
                        present
                        and valid_mask[frame, i, axe]
                        and np.isfinite(valeur)
                    ):
                        coordonnees.append(f"{float(valeur):.4f}")
                    else:
                        coordonnees.append("")

                writer.writerow([
                    frame,
                    noms[i],
                    int(present),
                    *coordonnees
                ])

print("\nConversion terminée !")
print(f"Fichier CSV : {CSV_PATH}")
print(f"Nombre d'images : {nb_frames}")
print(f"Nombre de points : {nb_points}")
