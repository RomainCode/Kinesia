"""
train.py - API d'Entraînement des Modèles de Reconnaissance de Signes (SLR) à Architectures Interchangeables.

Responsabilité unique :
Entraîner n'importe quelle architecture d'IA du projet (`multistream`, `multistream_paper`,
`transformer`, `gru`) sur le dataset LSFB (ou un dossier de séquences 3D) avec augmentation
de données 3D, évaluer ses performances sur le jeu de test, sauvegarder le modèle `.keras`
ainsi que son vocabulaire `_classes.json`, et retourner un `dict` standardisé (ou exporter un `.json`
de rapport d'entraînement).

UTILISATION :
1. Comme LIBRAIRIE Python :
    ```python
    import train

    # Entraîner un modèle Multi-Stream Bimanuel sur 50 classes
    report = train.train_model(
        architecture="multistream",
        top_n_classes=50,
        augment_factor=2,
        epochs=30,
        output_json="training_report_multistream.json"
    )
    print("Précision Test :", report["evaluation"]["test_accuracy_pct"], "%")

    # Entraîner un Transformer Pro ou un Bi-GRU avec la même API :
    report_tf = train.train_model(architecture="transformer", top_n_classes=50, epochs=30)
    report_gru = train.train_model(architecture="gru", top_n_classes=50, epochs=30)
    ```

2. En LIGNE DE COMMANDE (CLI) :
    ```bash
    # Entraîner le modèle Multi-Stream (12 flux) sur 200 mots avec facteur d'augmentation x2
    python train.py --model multistream --top_n 200 --max_samples 0 --augment_factor 2 --epochs 60

    # Entraîner le modèle Transformer Pro sur 50 mots
    python train.py --model transformer --top_n 50 --augment_factor 2 --epochs 40 -o report_tf.json

    # Entraîner le modèle Bi-GRU Résiduel + Attention
    python train.py --model gru --top_n 50 --augment_factor 2 --epochs 40 -o report_gru.json

    # Lister les architectures entraînables disponibles
    python train.py --list_architectures
    ```
"""

import os
import time
import json
import argparse
from typing import Optional, Union, Dict, Any, List, Tuple
import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from extract import NumpyEncoder
from predict import (
    CUSTOM_OBJECTS,
    ComputeMask,
    PositionalEmbedding,
    MaskedAveragePooling,
    ExpandAttentionMask,
    TemporalAttention,
    BODY_LINES_12,
    UPPER_BODY_12_INDICES,
    BODY_LINES_7_PAPER,
    HAND_LINES_6,
    compute_joint_line_distances,
    resample_sequence,
    compute_lds_descriptor,
)


# =====================================================================
# 1. REGISTRE DES ARCHITECTURES ENTRAÎNABLES
# =====================================================================

TRAINABLE_ARCHITECTURES: Dict[str, Dict[str, Any]] = {
    "multistream": {
        "default_output_model": "test_LSFB/lsfb_multistream_both_hands_model.keras",
        "description": "Multi-Stream Bimanuel 12 flux (6 Stacked LSTM + 6 MLP LDS + Meta-Learner)",
        "default_lr": 0.0001,
    },
    "multistream_paper": {
        "default_output_model": "test_LSFB/lsfb_multistream_paper_model.keras",
        "description": "Multi-Stream Papier 8 flux (12 joints haut du corps + Main dominante)",
        "default_lr": 0.0001,
    },
    "transformer": {
        "default_output_model": "test_LSFB/lsfb_transformer_pro_model.keras",
        "description": "Spatial-Temporal Transformer Pro (225 dims, Multi-Head Self-Attention Masquée + Warmup Cosine)",
        "default_lr": 0.001,
    },
    "gru": {
        "default_output_model": "test_LSFB/lsfb_gru_model.keras",
        "description": "Bidirectional GRU Résiduel 3 couches avec Attention Temporelle (TemporalAttention)",
        "default_lr": 0.001,
    },
}

ARCHITECTURE_ALIASES: Dict[str, str] = {
    "multistream_12": "multistream",
    "both_hands": "multistream",
    "multistream_8": "multistream_paper",
    "paper": "multistream_paper",
    "transformer_pro": "transformer",
    "bi_gru": "gru",
}


def list_trainable_architectures() -> Dict[str, Dict[str, Any]]:
    """Retourne un dictionnaire décrivant toutes les architectures entraînables."""
    return {
        k: {
            "architecture": k,
            "default_output_model": v["default_output_model"],
            "default_lr": v["default_lr"],
            "description": v["description"],
        }
        for k, v in TRAINABLE_ARCHITECTURES.items()
    }


def resolve_architecture(arch_key: str) -> str:
    """Normalise et valide le nom de l'architecture à entraîner."""
    norm = ARCHITECTURE_ALIASES.get(arch_key.lower(), arch_key.lower())
    if norm not in TRAINABLE_ARCHITECTURES:
        raise ValueError(
            f"Architecture '{arch_key}' inconnue. "
            f"Architectures disponibles : {list(TRAINABLE_ARCHITECTURES.keys())}"
        )
    return norm


# =====================================================================
# 2. OUTILS D'AUGMENTATION GÉOMÉTRIQUE 3D EN LIGNE
# =====================================================================

def random_rotation_matrix(max_angle_deg: float = 5.0) -> np.ndarray:
    """Génère une matrice de rotation 3D aléatoire dans SO(3) avec des angles faibles."""
    angles = np.radians(np.random.uniform(-max_angle_deg, max_angle_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sz], [0, 1, 0], [-sz, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def resample_with_time_warp(
    data: np.ndarray,
    target_frames: Optional[int] = None,
    warp_alpha: float = 0.0
) -> np.ndarray:
    """Rééchantillonne temporellement une séquence avec distorsion non-linéaire douce (Time Warping)."""
    T = data.shape[0]
    if T <= 1:
        return np.repeat(data, target_frames or T, axis=0).astype(np.float32)
    if target_frames is None:
        target_frames = T
    if T == target_frames and warp_alpha == 0.0:
        return data.astype(np.float32)

    orig_idx = np.linspace(0, 1, T)
    t = np.linspace(0, 1, target_frames)
    if warp_alpha > 0.0:
        alpha = np.random.uniform(-warp_alpha, warp_alpha)
        target_idx = np.clip(t + alpha * np.sin(np.pi * t), 0.0, 1.0)
    else:
        target_idx = t

    flat = data.reshape(T, -1)
    res = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for i in range(flat.shape[1]):
        res[:, i] = np.interp(target_idx, orig_idx, flat[:, i])
    return res.reshape((target_frames,) + data.shape[1:])


def augment_skeleton_3d(
    pose: np.ndarray,
    left_hand: np.ndarray,
    right_hand: np.ndarray,
    target_frames: Optional[int] = None,
    noise_std: float = 0.008,
    scale_range: Tuple[float, float] = (0.92, 1.08),
    rot_deg: float = 5.0,
    time_warp: float = 0.10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Applique une chaîne d'augmentation 3D réaliste :
    1. Time Warping non-linéaire
    2. Rotation 3D aléatoire SO(3)
    3. Facteur d'échelle isotrope
    4. Bruit gaussien (Jittering capteur)
    """
    p_aug = resample_with_time_warp(pose, target_frames=target_frames, warp_alpha=time_warp)
    l_aug = resample_with_time_warp(left_hand, target_frames=target_frames, warp_alpha=time_warp)
    r_aug = resample_with_time_warp(right_hand, target_frames=target_frames, warp_alpha=time_warp)

    if rot_deg > 0:
        R_body = random_rotation_matrix(rot_deg)
        p_aug = (p_aug @ R_body.T).astype(np.float32)
        R_lh = random_rotation_matrix(rot_deg * 0.8)
        R_rh = random_rotation_matrix(rot_deg * 0.8)
        l_aug = (l_aug @ R_lh.T).astype(np.float32)
        r_aug = (r_aug @ R_rh.T).astype(np.float32)

    if scale_range is not None:
        scale = float(np.random.uniform(scale_range[0], scale_range[1]))
        p_aug = (p_aug * scale).astype(np.float32)
        l_aug = (l_aug * scale).astype(np.float32)
        r_aug = (r_aug * scale).astype(np.float32)

    if noise_std > 0:
        p_aug = p_aug + np.random.normal(0, noise_std, p_aug.shape).astype(np.float32)
        if np.any(l_aug != 0):
            l_aug = l_aug + np.random.normal(0, noise_std, l_aug.shape).astype(np.float32)
        if np.any(r_aug != 0):
            r_aug = r_aug + np.random.normal(0, noise_std, r_aug.shape).astype(np.float32)

    return p_aug, l_aug, r_aug


# =====================================================================
# 3. CHARGEMENT ET PRÉPARATION DU DATASET LSFB
# =====================================================================

def resolve_dataset_dir(dataset_dir: str = "dataset") -> str:
    """Résout automatiquement le chemin du dossier dataset LSFB."""
    if os.path.exists(os.path.join(dataset_dir, "instances.csv")):
        return dataset_dir
    alt_dir = os.path.join("test_LSFB", dataset_dir)
    if os.path.exists(os.path.join(alt_dir, "instances.csv")):
        return alt_dir
    raise FileNotFoundError(
        f"Dataset LSFB introuvable dans '{dataset_dir}' ni dans '{alt_dir}' (instances.csv manquant)."
    )


def export_word_counts_csv(
    dataset_dir: str = "dataset",
    output_csv: str = "lsfb_word_occurrences.csv",
    min_occurrences: int = 1,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Analyse l'intégralité du corpus LSFB téléchargé (fichiers .npy présents),
    recense chaque mot (signe) avec son nombre d'occurrences, et exporte un fichier CSV.
    """
    resolved_dir = resolve_dataset_dir(dataset_dir)
    instances_path = os.path.join(resolved_dir, "instances.csv")
    pose_dir = os.path.join(resolved_dir, "poses_raw", "pose")

    df = pd.read_csv(instances_path)
    available_pose = (
        {f.replace(".npy", "") for f in os.listdir(pose_dir) if f.endswith(".npy")}
        if os.path.exists(pose_dir)
        else set()
    )
    df_available = df[df["id"].isin(available_pose)]

    counts = df_available["sign"].value_counts()
    counts = counts[counts >= min_occurrences]
    total_videos = int(counts.sum())

    rows = []
    cum_videos = 0
    for rank, (word, count) in enumerate(counts.items(), start=1):
        c = int(count)
        cum_videos += c
        rows.append({
            "rank": rank,
            "word": str(word),
            "occurrences": c,
            "percentage": round((c / max(1, total_videos)) * 100.0, 4),
            "cumulative_percentage": round((cum_videos / max(1, total_videos)) * 100.0, 2),
        })

    out_df = pd.DataFrame(rows)
    if output_csv:
        out_dir = os.path.dirname(output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_df.to_csv(output_csv, index=False, encoding="utf-8")
        if verbose:
            print(f"Inventaire CSV des mots exporté dans : '{output_csv}' ({len(rows)} mots uniques, {total_videos} vidéos)")

    return {
        "output_csv": output_csv,
        "total_unique_words": len(rows),
        "total_available_videos": total_videos,
        "words": rows,
    }


def resolve_selected_words(
    df_available: pd.DataFrame,
    selected_words: Optional[Union[List[str], str]] = None,
    top_n_classes: int = 10
) -> List[str]:
    """
    Résout la liste exacte des mots (signes) à utiliser pour l'entraînement :
    - Si `selected_words` est fourni (liste Python, chaîne séparée par des virgules, ou fichier .csv / .json / .txt),
      filtre et valide les mots demandés.
    - Sinon, sélectionne automatiquement les `top_n_classes` mots les plus fréquents.
    """
    available_counts = df_available["sign"].value_counts()
    available_set = set(available_counts.index.astype(str))

    if selected_words is None:
        return available_counts.nlargest(top_n_classes).index.astype(str).tolist()

    raw_list: List[str] = []
    if isinstance(selected_words, list):
        for item in selected_words:
            for part in str(item).split(","):
                if part.strip():
                    raw_list.append(part.strip())
    elif isinstance(selected_words, str):
        if os.path.exists(selected_words):
            ext = os.path.splitext(selected_words)[1].lower()
            if ext == ".json":
                with open(selected_words, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    raw_list = [str(x).strip() for x in data if str(x).strip()]
                elif isinstance(data, dict) and "classes" in data:
                    raw_list = [str(x).strip() for x in data["classes"] if str(x).strip()]
            elif ext == ".csv":
                csv_df = pd.read_csv(selected_words)
                col = next((c for c in ["word", "sign", "mot", "gloss", "label"] if c in csv_df.columns), csv_df.columns[0])
                raw_list = [str(x).strip() for x in csv_df[col].dropna().tolist() if str(x).strip()]
            else:
                with open(selected_words, "r", encoding="utf-8") as f:
                    for line in f:
                        for part in line.split(","):
                            if part.strip():
                                raw_list.append(part.strip())
        else:
            raw_list = [part.strip() for part in selected_words.split(",") if part.strip()]

    # Dédoublonnage en préservant l'ordre et vérification de disponibilité
    valid_words: List[str] = []
    missing_words: List[str] = []
    seen = set()
    for w in raw_list:
        if w in seen:
            continue
        seen.add(w)
        if w in available_set:
            valid_words.append(w)
        else:
            missing_words.append(w)

    if missing_words:
        print(f"  [ATTENTION] Mots introuvables dans le dataset (ignorés) : {missing_words}")

    if len(valid_words) < 2:
        raise ValueError(
            f"Il faut au moins 2 mots valides pour entraîner un classifieur (trouvés : {valid_words}). "
            f"Consultez 'lsfb_word_occurrences.csv' pour voir la liste exacte des mots disponibles."
        )

    return valid_words


def build_multistream_12_sample(body_48: np.ndarray, rh_48: np.ndarray, lh_48: np.ndarray) -> Dict[str, np.ndarray]:
    """Construit les 12 flux d'entrée pour un échantillon de 48 frames."""
    bc_feat = body_48.reshape(48, -1)
    rhc_feat = rh_48.reshape(48, -1)
    lhc_feat = lh_48.reshape(48, -1)

    bd_feat = compute_joint_line_distances(body_48, BODY_LINES_12)
    rhd_feat = compute_joint_line_distances(rh_48, HAND_LINES_6)
    lhd_feat = compute_joint_line_distances(lh_48, HAND_LINES_6)

    return {
        "in_body_coords": bc_feat,
        "in_rh_coords": rhc_feat,
        "in_lh_coords": lhc_feat,
        "in_body_dist": bd_feat,
        "in_rh_dist": rhd_feat,
        "in_lh_dist": lhd_feat,
        "in_lds_bc": compute_lds_descriptor(bc_feat, 128),
        "in_lds_rhc": compute_lds_descriptor(rhc_feat, 128),
        "in_lds_lhc": compute_lds_descriptor(lhc_feat, 128),
        "in_lds_bd": compute_lds_descriptor(bd_feat, 128),
        "in_lds_rhd": compute_lds_descriptor(rhd_feat, 128),
        "in_lds_lhd": compute_lds_descriptor(lhd_feat, 128),
    }


def build_multistream_8_sample(body_33_48: np.ndarray, rh_48: np.ndarray, lh_48: np.ndarray) -> Dict[str, np.ndarray]:
    """Construit les 8 flux d'entrée (modèle papier : 12 joints corps + main dominante) pour 48 frames."""
    body_12 = body_33_48[:, UPPER_BODY_12_INDICES, :]
    hand_48 = rh_48 if np.any(rh_48 != 0) else lh_48

    bc_feat = body_12.reshape(48, -1)
    hc_feat = hand_48.reshape(48, -1)
    bd_feat = compute_joint_line_distances(body_12, BODY_LINES_7_PAPER)
    hd_feat = compute_joint_line_distances(hand_48, HAND_LINES_6)

    return {
        "in_body_coords": bc_feat,
        "in_hand_coords": hc_feat,
        "in_body_dist": bd_feat,
        "in_hand_dist": hd_feat,
        "in_lds_bc": compute_lds_descriptor(bc_feat, 128),
        "in_lds_hc": compute_lds_descriptor(hc_feat, 128),
        "in_lds_bd": compute_lds_descriptor(bd_feat, 128),
        "in_lds_hd": compute_lds_descriptor(hd_feat, 128),
    }


def load_training_dataset(
    architecture: str,
    dataset_dir: str = "dataset",
    top_n_classes: int = 10,
    selected_words: Optional[Union[List[str], str]] = None,
    max_samples_per_class: Optional[int] = 100,
    augment_factor: int = 2,
    max_frames: int = 100,
    noise_std: float = 0.008,
    rot_deg: float = 5.0,
    time_warp: float = 0.10,
    test_size: float = 0.2,
    random_state: int = 42,
    verbose: bool = True
) -> Tuple[Any, np.ndarray, Any, np.ndarray, List[str], Dict[str, int]]:
    """
    Charge le dataset LSFB, filtre selon `selected_words` (ou `top_n_classes`),
    effectue la séparation Train/Test stricte au niveau des vidéos,
    et prépare les tenseurs adaptés à l'architecture cible (`multistream`, `transformer`, `gru`).
    """
    resolved_dir = resolve_dataset_dir(dataset_dir)
    instances_path = os.path.join(resolved_dir, "instances.csv")
    pose_dir = os.path.join(resolved_dir, "poses_raw", "pose")
    left_hand_dir = os.path.join(resolved_dir, "poses_raw", "left_hand")
    right_hand_dir = os.path.join(resolved_dir, "poses_raw", "right_hand")

    df = pd.read_csv(instances_path)
    available_pose = (
        {f.replace(".npy", "") for f in os.listdir(pose_dir) if f.endswith(".npy")}
        if os.path.exists(pose_dir)
        else set()
    )
    df_available = df[df["id"].isin(available_pose)]

    top_classes = resolve_selected_words(
        df_available=df_available,
        selected_words=selected_words,
        top_n_classes=top_n_classes,
    )
    df_filtered = df_available[df_available["sign"].isin(top_classes)]
    # Garde uniquement les classes ayant au moins 2 vidéos pour permettre le train_test_split stratifié
    valid_class_counts = df_filtered["sign"].value_counts()
    stratifiable_classes = valid_class_counts[valid_class_counts >= 2].index.tolist()
    if len(stratifiable_classes) < len(top_classes):
        dropped = set(top_classes) - set(stratifiable_classes)
        print(f"  [ATTENTION] Mots ayant moins de 2 vidéos (exclus du split Train/Test) : {sorted(dropped)}")
        top_classes = [c for c in top_classes if c in stratifiable_classes]
        df_filtered = df_filtered[df_filtered["sign"].isin(top_classes)]

    if max_samples_per_class is not None and max_samples_per_class > 0:
        df_filtered = df_filtered.groupby("sign").head(max_samples_per_class).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df_filtered,
        test_size=test_size,
        random_state=random_state,
        stratify=df_filtered["sign"],
    )

    if verbose:
        print("=" * 70)
        print(f"PRÉPARATION DU DATASET LSFB | Architecture : {architecture}")
        print("=" * 70)
        print(f"Classes sélectionnées : {len(top_classes)} | Vidéos : {len(train_df)} Train / {len(test_df)} Test")
        print(f"Augmentation 3D Train : x{augment_factor}")

    is_ms12 = architecture == "multistream"
    is_ms8 = architecture == "multistream_paper"

    def process_subset(df_sub: pd.DataFrame, is_train: bool):
        if is_ms12:
            keys = [
                "in_body_coords", "in_rh_coords", "in_lh_coords",
                "in_body_dist", "in_rh_dist", "in_lh_dist",
                "in_lds_bc", "in_lds_rhc", "in_lds_lhc",
                "in_lds_bd", "in_lds_rhd", "in_lds_lhd",
            ]
            streams = {k: [] for k in keys}
        elif is_ms8:
            keys = [
                "in_body_coords", "in_hand_coords",
                "in_body_dist", "in_hand_dist",
                "in_lds_bc", "in_lds_hc", "in_lds_bd", "in_lds_hd",
            ]
            streams = {k: [] for k in keys}
        else:
            sequences_225 = []

        labels = []
        total_rows = len(df_sub)
        step_log = max(1, min(50, total_rows // 10))

        for count, (_, row) in enumerate(df_sub.iterrows(), start=1):
            sign_id, label = row["id"], row["sign"]
            p_path = os.path.join(pose_dir, f"{sign_id}.npy")
            l_path = os.path.join(left_hand_dir, f"{sign_id}.npy")
            r_path = os.path.join(right_hand_dir, f"{sign_id}.npy")

            if not os.path.exists(p_path):
                continue

            pose_raw = np.nan_to_num(np.load(p_path)).astype(np.float32)
            if pose_raw.shape[0] < 2:
                continue

            T = pose_raw.shape[0]
            lh_raw = np.nan_to_num(np.load(l_path)).astype(np.float32) if os.path.exists(l_path) else np.zeros((T, 21, 3), dtype=np.float32)
            rh_raw = np.nan_to_num(np.load(r_path)).astype(np.float32) if os.path.exists(r_path) else np.zeros((T, 21, 3), dtype=np.float32)

            min_T = min(T, lh_raw.shape[0], rh_raw.shape[0])
            if min_T < 2:
                continue

            pose_raw = pose_raw[:min_T]
            lh_raw = lh_raw[:min_T]
            rh_raw = rh_raw[:min_T]

            neck = 0.5 * (pose_raw[:, 11:12, :] + pose_raw[:, 12:13, :])
            body_33 = pose_raw - neck

            if is_ms12 or is_ms8:
                lh_local = lh_raw - lh_raw[:, 0:1, :]
                rh_local = rh_raw - rh_raw[:, 0:1, :]

                b_48 = resample_sequence(body_33, target_frames=48)
                r_48 = resample_sequence(rh_local, target_frames=48)
                l_48 = resample_sequence(lh_local, target_frames=48)

                sample = build_multistream_12_sample(b_48, r_48, l_48) if is_ms12 else build_multistream_8_sample(b_48, r_48, l_48)
                for k in streams:
                    streams[k].append(sample[k])
                labels.append(label)

                if is_train and augment_factor > 1:
                    for _ in range(augment_factor - 1):
                        b_aug, l_aug, r_aug = augment_skeleton_3d(
                            body_33, lh_local, rh_local,
                            target_frames=48, noise_std=noise_std, rot_deg=rot_deg, time_warp=time_warp
                        )
                        aug_sample = build_multistream_12_sample(b_aug, r_aug, l_aug) if is_ms12 else build_multistream_8_sample(b_aug, r_aug, l_aug)
                        for k in streams:
                            streams[k].append(aug_sample[k])
                        labels.append(label)
            else:
                lh_neck = lh_raw - neck
                rh_neck = rh_raw - neck
                feat_orig = np.concatenate([
                    body_33.reshape(min_T, -1),
                    lh_neck.reshape(min_T, -1),
                    rh_neck.reshape(min_T, -1),
                ], axis=1)
                sequences_225.append(feat_orig)
                labels.append(label)

                if is_train and augment_factor > 1:
                    for _ in range(augment_factor - 1):
                        b_aug, l_aug, r_aug = augment_skeleton_3d(
                            body_33, lh_neck, rh_neck,
                            target_frames=None, noise_std=noise_std, rot_deg=rot_deg, time_warp=time_warp
                        )
                        T_aug = b_aug.shape[0]
                        feat_aug = np.concatenate([
                            b_aug.reshape(T_aug, -1),
                            l_aug.reshape(T_aug, -1),
                            r_aug.reshape(T_aug, -1),
                        ], axis=1)
                        sequences_225.append(feat_aug)
                        labels.append(label)

            if verbose and (count % step_log == 0 or count == total_rows):
                pct = (count / total_rows) * 100.0
                split_tag = "Train" if is_train else "Test"
                print(f"  > [{split_tag} {pct:5.1f}%] {count}/{total_rows} vidéos ({len(labels)} séquences)")

        if is_ms12 or is_ms8:
            X_out = {k: np.array(v, dtype=np.float32) for k, v in streams.items()}
        else:
            X_out = pad_sequences(sequences_225, maxlen=max_frames, dtype="float32", padding="post", truncating="post")
        return X_out, labels

    X_train, y_train_labels = process_subset(train_df, is_train=True)
    X_test, y_test_labels = process_subset(test_df, is_train=False)

    encoder = LabelEncoder()
    encoder.fit(top_classes)
    class_names = list(encoder.classes_)
    y_train = to_categorical(encoder.transform(y_train_labels), num_classes=len(class_names))
    y_test = to_categorical(encoder.transform(y_test_labels), num_classes=len(class_names))

    stats = {
        "raw_train_videos": int(len(train_df)),
        "raw_test_videos": int(len(test_df)),
        "train_sequences": int(len(y_train)),
        "test_sequences": int(len(y_test)),
    }
    return X_train, y_train, X_test, y_test, class_names, stats


# =====================================================================
# 4. CONSTRUCTEURS DES ARCHITECTURES NEURONALES
# =====================================================================

class WarmupCosineDecayCallback(tf.keras.callbacks.Callback):
    """Ordonnanceur de taux d'apprentissage Cosine Decay avec Warmup linéaire."""

    def __init__(self, max_lr: float, epochs: int, warmup_epochs: int = 5):
        super().__init__()
        self.max_lr = max_lr
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs

    def on_epoch_begin(self, epoch: int, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.max_lr * ((epoch + 1) / max(1, self.warmup_epochs))
        else:
            progress = (epoch - self.warmup_epochs) / max(1, (self.epochs - self.warmup_epochs))
            lr = self.max_lr * 0.5 * (1.0 + np.cos(np.pi * progress))
        try:
            self.model.optimizer.learning_rate = lr
        except AttributeError:
            tf.keras.backend.set_value(self.model.optimizer.lr, lr)


class CompactProgressCallback(tf.keras.callbacks.Callback):
    """
    Affiche une barre de progression compacte sur une seule ligne (< 100 caractères)
    pour éviter le retour à la ligne intempestif dans PowerShell quand le modèle
    possède 14 sorties (Multi-Stream).
    """

    def __init__(self, epochs: int, steps_per_epoch: int):
        super().__init__()
        self.epochs = epochs
        self.steps_per_epoch = max(1, steps_per_epoch)
        self.epoch_t0 = 0.0
        self.current_epoch = 0

    def on_epoch_begin(self, epoch: int, logs=None):
        self.current_epoch = epoch + 1
        self.epoch_t0 = time.time()
        print(f"Epoch {self.current_epoch}/{self.epochs}")

    def on_train_batch_end(self, batch: int, logs=None):
        logs = logs or {}
        step = batch + 1
        # Rafraîchit tous les 10 steps ou au dernier step pour ne pas ralentir la console Windows
        if step % 10 != 0 and step != self.steps_per_epoch:
            return
        elapsed = max(1e-3, time.time() - self.epoch_t0)
        ms_per_step = (elapsed / step) * 1000.0
        eta_sec = int(max(0.0, (self.steps_per_epoch - step) * (elapsed / step)))
        eta_m, eta_s = divmod(eta_sec, 60)

        acc = logs.get("final_output_accuracy", logs.get("accuracy", 0.0))
        f_loss = logs.get("final_output_loss", logs.get("loss", 0.0))
        tot_loss = logs.get("loss", 0.0)

        bar_len = 18
        filled = int(round(bar_len * step / self.steps_per_epoch))
        bar = "=" * filled + "." * (bar_len - filled)

        msg = (
            f"\r  {step:4d}/{self.steps_per_epoch} [{bar}] "
            f"ETA {eta_m:02d}:{eta_s:02d} ({ms_per_step:3.0f}ms/step) - "
            f"acc: {acc:.4f} - final_loss: {f_loss:.4f} - total_loss: {tot_loss:.4f}"
        )
        print(msg, end="", flush=True)

    def on_epoch_end(self, epoch: int, logs=None):
        logs = logs or {}
        elapsed = time.time() - self.epoch_t0
        acc = logs.get("final_output_accuracy", logs.get("accuracy", 0.0))
        val_acc = logs.get("val_final_output_accuracy", logs.get("val_accuracy", 0.0))
        f_loss = logs.get("final_output_loss", logs.get("loss", 0.0))
        val_f_loss = logs.get("val_final_output_loss", logs.get("val_loss", 0.0))
        try:
            lr_val = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        except Exception:
            lr_val = 0.0

        msg = (
            f"\r  {self.steps_per_epoch}/{self.steps_per_epoch} [{'=' * 18}] "
            f"{elapsed:5.1f}s - acc: {acc:.4f} - loss: {f_loss:.4f} - "
            f"val_acc: {val_acc:.4f} - val_loss: {val_f_loss:.4f} - lr: {lr_val:.1e}\n"
        )
        print(msg, end="", flush=True)


def build_multistream_12_model(num_classes: int, T: int = 48) -> tf.keras.Model:
    """
    Construit l'architecture Multi-Stream Bimanuelle à 12 flux + Meta-Learner sans bottleneck.
    - Chaque flux conserve une largeur rapide de 128 unités (`12 * 128 = 1536` caractéristiques concaténées)
      afin de préserver la vitesse d'entraînement des 9 couches LSTM (~90s/époque sur 500 classes).
    - Le goulot d'étranglement est supprimé dans le Meta-Learner, qui projette les 1536 caractéristiques
      vers `meta_dim = max(128, min(1024, num_classes))` (ex: 500 neurones pour 500 classes) avant la sortie Softmax.
    """
    meta_dim = max(128, min(1024, num_classes)) if num_classes > 128 else 128

    in_bc = layers.Input(shape=(T, 99), name="in_body_coords")
    in_rhc = layers.Input(shape=(T, 63), name="in_rh_coords")
    in_lhc = layers.Input(shape=(T, 63), name="in_lh_coords")
    in_bd = layers.Input(shape=(T, 396), name="in_body_dist")
    in_rhd = layers.Input(shape=(T, 126), name="in_rh_dist")
    in_lhd = layers.Input(shape=(T, 126), name="in_lh_dist")

    in_lds_bc = layers.Input(shape=(128,), name="in_lds_bc")
    in_lds_rhc = layers.Input(shape=(128,), name="in_lds_rhc")
    in_lds_lhc = layers.Input(shape=(128,), name="in_lds_lhc")
    in_lds_bd = layers.Input(shape=(128,), name="in_lds_bd")
    in_lds_rhd = layers.Input(shape=(128,), name="in_lds_rhd")
    in_lds_lhd = layers.Input(shape=(128,), name="in_lds_lhd")

    def build_coord_lstm(inp, out_name):
        x = layers.LSTM(128, return_sequences=True)(inp)
        x = layers.Dropout(0.3)(x)
        feat = layers.LSTM(128)(x)
        feat = layers.Dropout(0.3)(feat)
        out = layers.Dense(num_classes, activation="softmax", name=out_name)(feat)
        return feat, out

    def build_dist_lstm(inp, out_name):
        feat = layers.LSTM(128)(inp)
        feat = layers.Dropout(0.3)(feat)
        out = layers.Dense(num_classes, activation="softmax", name=out_name)(feat)
        return feat, out

    def build_lds_fc(inp, out_name):
        x = layers.Dense(512, activation="relu")(inp)
        x = layers.Dropout(0.3)(x)
        feat = layers.Dense(128, activation="relu")(x)
        feat = layers.Dropout(0.3)(feat)
        out = layers.Dense(num_classes, activation="softmax", name=out_name)(feat)
        return feat, out

    f1, o1 = build_coord_lstm(in_bc, "out_body_coords")
    f2, o2 = build_coord_lstm(in_rhc, "out_rh_coords")
    f3, o3 = build_coord_lstm(in_lhc, "out_lh_coords")
    f4, o4 = build_dist_lstm(in_bd, "out_body_dist")
    f5, o5 = build_dist_lstm(in_rhd, "out_rh_dist")
    f6, o6 = build_dist_lstm(in_lhd, "out_lh_dist")

    f7, o7 = build_lds_fc(in_lds_bc, "out_lds_bc")
    f8, o8 = build_lds_fc(in_lds_rhc, "out_lds_rhc")
    f9, o9 = build_lds_fc(in_lds_lhc, "out_lds_lhc")
    f10, o10 = build_lds_fc(in_lds_bd, "out_lds_bd")
    f11, o11 = build_lds_fc(in_lds_rhd, "out_lds_rhd")
    f12, o12 = build_lds_fc(in_lds_lhd, "out_lds_lhd")

    avg_12 = layers.Average(name="avg_12_streams")([o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12])
    concat_feats = layers.Concatenate(name="concat_12_streams")([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12])

    # Meta-Learner sans bottleneck (dimension >= num_classes) avec normalisation
    meta_fc = layers.Dense(meta_dim, activation="relu", name="meta_dense")(concat_feats)
    meta_fc = layers.LayerNormalization(name="meta_ln")(meta_fc)
    meta_fc = layers.Dropout(0.3)(meta_fc)

    out_meta = layers.Dense(num_classes, activation="softmax", name="out_meta")(meta_fc)
    final_output = layers.Average(name="final_output")([avg_12, out_meta])

    return models.Model(
        inputs=[
            in_bc, in_rhc, in_lhc, in_bd, in_rhd, in_lhd,
            in_lds_bc, in_lds_rhc, in_lds_lhc, in_lds_bd, in_lds_rhd, in_lds_lhd,
        ],
        outputs=[final_output, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, out_meta],
        name="Proposed_Deep_Network_BothHands_SLR",
    )


def build_multistream_8_model(num_classes: int, T: int = 48) -> tf.keras.Model:
    """Construit l'architecture Multi-Stream Papier à 8 flux (Meta-Learner sans bottleneck)."""
    meta_dim = max(128, min(1024, num_classes)) if num_classes > 128 else 128

    in_bc = layers.Input(shape=(T, 36), name="in_body_coords")
    in_hc = layers.Input(shape=(T, 63), name="in_hand_coords")
    in_bd = layers.Input(shape=(T, 84), name="in_body_dist")
    in_hd = layers.Input(shape=(T, 126), name="in_hand_dist")

    in_lds_bc = layers.Input(shape=(128,), name="in_lds_bc")
    in_lds_hc = layers.Input(shape=(128,), name="in_lds_hc")
    in_lds_bd = layers.Input(shape=(128,), name="in_lds_bd")
    in_lds_hd = layers.Input(shape=(128,), name="in_lds_hd")

    x1 = layers.LSTM(128, return_sequences=True)(in_bc)
    x1 = layers.Dropout(0.3)(x1)
    f1 = layers.Dropout(0.3)(layers.LSTM(128)(x1))
    o1 = layers.Dense(num_classes, activation="softmax", name="out_body_coords")(f1)

    x2 = layers.LSTM(128, return_sequences=True)(in_hc)
    x2 = layers.Dropout(0.3)(x2)
    f2 = layers.Dropout(0.3)(layers.LSTM(128)(x2))
    o2 = layers.Dense(num_classes, activation="softmax", name="out_hand_coords")(f2)

    f3 = layers.Dropout(0.3)(layers.LSTM(128)(in_bd))
    o3 = layers.Dense(num_classes, activation="softmax", name="out_body_dist")(f3)

    f4 = layers.Dropout(0.3)(layers.LSTM(128)(in_hd))
    o4 = layers.Dense(num_classes, activation="softmax", name="out_hand_dist")(f4)

    def build_fc(inp, out_name):
        x = layers.Dropout(0.3)(layers.Dense(512, activation="relu")(inp))
        feat = layers.Dropout(0.3)(layers.Dense(128, activation="relu")(x))
        out = layers.Dense(num_classes, activation="softmax", name=out_name)(feat)
        return feat, out

    f5, o5 = build_fc(in_lds_bc, "out_lds_bc")
    f6, o6 = build_fc(in_lds_hc, "out_lds_hc")
    f7, o7 = build_fc(in_lds_bd, "out_lds_bd")
    f8, o8 = build_fc(in_lds_hd, "out_lds_hd")

    avg_8 = layers.Average(name="avg_8_streams")([o1, o2, o3, o4, o5, o6, o7, o8])
    concat_feats = layers.Concatenate(name="concat_8_streams")([f1, f2, f3, f4, f5, f6, f7, f8])
    meta_fc = layers.Dense(meta_dim, activation="relu", name="meta_dense")(concat_feats)
    meta_fc = layers.LayerNormalization(name="meta_ln")(meta_fc)
    meta_fc = layers.Dropout(0.3)(meta_fc)
    out_meta = layers.Dense(num_classes, activation="softmax", name="out_meta")(meta_fc)
    final_output = layers.Average(name="final_output")([avg_8, out_meta])

    return models.Model(
        inputs=[in_bc, in_hc, in_bd, in_hd, in_lds_bc, in_lds_hc, in_lds_bd, in_lds_hd],
        outputs=[final_output, o1, o2, o3, o4, o5, o6, o7, o8, out_meta],
        name="Proposed_Deep_Network_SLR",
    )


def build_transformer_pro_model(
    num_classes: int,
    max_frames: int = 100,
    num_features: int = 225,
    num_blocks: int = 3,
    embed_dim: int = 128,
    num_heads: int = 4
) -> tf.keras.Model:
    """Construit l'architecture Spatial-Temporal Transformer Pro."""
    inputs = layers.Input(shape=(max_frames, num_features))
    padding_mask = ComputeMask()(inputs)
    attention_mask = ExpandAttentionMask()(padding_mask)

    x = layers.Dense(embed_dim)(inputs)
    x = PositionalEmbedding(max_frames=max_frames, embed_dim=embed_dim)(x)

    for _ in range(num_blocks):
        x_norm = layers.LayerNormalization(epsilon=1e-6)(x)
        att_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, dropout=0.2)(
            x_norm, x_norm, attention_mask=attention_mask
        )
        x = layers.Add()([x, att_out])

        x_norm2 = layers.LayerNormalization(epsilon=1e-6)(x)
        ffn = layers.Dense(embed_dim, activation="relu")(x_norm2)
        ffn = layers.Dropout(0.2)(ffn)
        ffn = layers.Dense(embed_dim)(ffn)
        x = layers.Add()([x, ffn])

    x = MaskedAveragePooling()([x, padding_mask])
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="Transformer_Pro_SLR")


def build_bigru_attention_model(
    num_classes: int,
    max_frames: int = 100,
    num_features: int = 225
) -> tf.keras.Model:
    """Construit l'architecture Bi-GRU Résiduelle à 3 couches + TemporalAttention."""
    inputs = layers.Input(shape=(max_frames, num_features), name="input_sequences")
    x = layers.Masking(mask_value=0.0, name="masking")(inputs)

    gru1 = layers.Bidirectional(
        layers.GRU(128, return_sequences=True, recurrent_dropout=0.15, name="gru_1"),
        name="bigru_1",
    )(x)
    gru1 = layers.LayerNormalization(name="ln_gru1")(gru1)
    gru1 = layers.Dropout(0.3, name="drop_gru1")(gru1)

    gru2 = layers.Bidirectional(
        layers.GRU(128, return_sequences=True, recurrent_dropout=0.15, name="gru_2"),
        name="bigru_2",
    )(gru1)
    gru2 = layers.LayerNormalization(name="ln_gru2")(gru2)
    gru2 = layers.Dropout(0.3, name="drop_gru2")(gru2)
    gru2 = layers.Add(name="residual_1")([gru1, gru2])

    gru3 = layers.Bidirectional(
        layers.GRU(64, return_sequences=True, recurrent_dropout=0.15, name="gru_3"),
        name="bigru_3",
    )(gru2)
    gru3 = layers.LayerNormalization(name="ln_gru3")(gru3)
    gru3 = layers.Dropout(0.3, name="drop_gru3")(gru3)

    context = TemporalAttention(units=128, name="temporal_attention")(gru3)

    d1 = layers.Dense(256, activation="relu", name="dense_head_1")(context)
    d1 = layers.LayerNormalization(name="ln_dense1")(d1)
    d1 = layers.Dropout(0.4, name="drop_dense1")(d1)

    d2 = layers.Dense(128, activation="relu", name="dense_head_2")(d1)
    d2 = layers.LayerNormalization(name="ln_dense2")(d2)
    d2 = layers.Dropout(0.3, name="drop_dense2")(d2)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(d2)
    return models.Model(inputs=inputs, outputs=outputs, name="BiGRU_Attention_LSFB")


# =====================================================================
# 5. API PRINCIPALE D'ENTRAÎNEMENT (train_model)
# =====================================================================

def load_pretrained_weights_smart(
    new_model: tf.keras.Model,
    pretrained_path: str,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Charge un modèle `.keras` pré-entraîné et transfère ses poids dans `new_model` :
    - Si la structure et le nombre de classes sont identiques (`exact_match`), copie tous les poids directement.
    - Si le nombre de classes a changé (`transfer_backbone`), transfère les poids de toutes les couches
      extractrices (LSTM, GRU, Attention, Dense intermédiaires) ayant les mêmes dimensions et réinitialise
      uniquement les têtes de classification Softmax finales.
    """
    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError(f"Modèle pré-entraîné introuvable : '{pretrained_path}'")

    try:
        old_model = tf.keras.models.load_model(pretrained_path, custom_objects=CUSTOM_OBJECTS, compile=False)
    except Exception:
        old_model = tf.keras.models.load_model(pretrained_path, compile=False)

    # Cas 1 : Même architecture et exactement les mêmes formes pour toutes les couches
    try:
        new_model.set_weights(old_model.get_weights())
        if verbose:
            print(f"  > [Reprise exacte] 100 % des poids chargés depuis '{pretrained_path}'")
        return {
            "pretrained_path": pretrained_path,
            "mode": "exact_match",
            "transferred_layers": len(new_model.layers),
            "skipped_layers": 0,
        }
    except Exception:
        pass

    # Cas 2 : Transfer learning couche par couche (quand le nombre de classes change)
    transferred = 0
    skipped = 0
    old_layers_by_name = {layer.name: layer for layer in old_model.layers}

    for i, new_layer in enumerate(new_model.layers):
        new_w = new_layer.get_weights()
        if not new_w:
            continue

        candidate_layer = old_layers_by_name.get(new_layer.name)
        if candidate_layer is None and i < len(old_model.layers):
            candidate_layer = old_model.layers[i]

        if candidate_layer is not None:
            old_w = candidate_layer.get_weights()
            if len(old_w) == len(new_w) and all(ow.shape == nw.shape for ow, nw in zip(old_w, new_w)):
                new_layer.set_weights(old_w)
                transferred += 1
            else:
                skipped += 1
        else:
            skipped += 1

    if verbose:
        print(
            f"  > [Transfer Learning] {transferred} couches transférées depuis '{pretrained_path}' "
            f"({skipped} couches de sortie réinitialisées pour le nouveau vocabulaire)."
        )

    return {
        "pretrained_path": pretrained_path,
        "mode": "transfer_backbone",
        "transferred_layers": transferred,
        "skipped_layers": skipped,
    }


def train_model(
    architecture: str = "multistream",
    dataset_dir: str = "dataset",
    top_n_classes: int = 10,
    selected_words: Optional[Union[List[str], str]] = None,
    resume_from: Optional[str] = None,
    max_samples_per_class: Optional[int] = 100,
    augment_factor: int = 2,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: Optional[float] = None,
    max_frames: int = 100,
    num_blocks: int = 3,
    noise_std: float = 0.008,
    rot_deg: float = 5.0,
    time_warp: float = 0.10,
    save_model_path: Optional[str] = None,
    output_json: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    API d'entraînement unifiée : prépare le dataset LSFB (sur les `selected_words` choisis
    ou les `top_n_classes` les plus fréquents), construit ou reprend un modèle pré-entraîné
    (`resume_from`), évalue la précision Top-1 et Top-3 sur le jeu de test, sauvegarde le fichier
    `.keras` et le fichier `_classes.json`, et retourne un `dict` complet.
    """
    t0 = time.time()
    arch = resolve_architecture(architecture)
    spec = TRAINABLE_ARCHITECTURES[arch]
    lr = learning_rate if learning_rate is not None else spec["default_lr"]
    target_model_path = save_model_path or spec["default_output_model"]

    # Si on reprend un modèle pré-entraîné sans avoir spécifié de mots, on recharge automatiquement
    # son fichier `_classes.json` associé s'il existe afin de conserver exactement le même vocabulaire
    if resume_from and selected_words is None:
        assoc_classes = os.path.splitext(resume_from)[0] + "_classes.json"
        if os.path.isfile(assoc_classes):
            selected_words = assoc_classes
            if verbose:
                print(f"Vocabulaire rechargé depuis le modèle pré-entraîné : '{assoc_classes}'")

    # 1. Chargement et augmentation des données
    X_train, y_train, X_test, y_test, class_names, data_stats = load_training_dataset(
        architecture=arch,
        dataset_dir=dataset_dir,
        top_n_classes=top_n_classes,
        selected_words=selected_words,
        max_samples_per_class=max_samples_per_class,
        augment_factor=augment_factor,
        max_frames=max_frames,
        noise_std=noise_std,
        rot_deg=rot_deg,
        time_warp=time_warp,
        verbose=verbose,
    )
    num_classes = len(class_names)

    # 2. Construction et compilation du modèle
    callbacks = []
    if arch == "multistream":
        model = build_multistream_12_model(num_classes=num_classes, T=48)
        stream_names = [
            "out_body_coords", "out_rh_coords", "out_lh_coords",
            "out_body_dist", "out_rh_dist", "out_lh_dist",
            "out_lds_bc", "out_lds_rhc", "out_lds_lhc",
            "out_lds_bd", "out_lds_rhd", "out_lds_lhd",
        ]
        losses = {"final_output": "categorical_crossentropy", "out_meta": "categorical_crossentropy"}
        loss_weights = {"final_output": 1.0, "out_meta": 0.35}
        for s_name in stream_names:
            losses[s_name] = "categorical_crossentropy"
            loss_weights[s_name] = 0.08
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
            loss=losses,
            loss_weights=loss_weights,
            metrics={"final_output": "accuracy"},
        )
        callbacks.extend([
            ReduceLROnPlateau(
                monitor="val_final_output_accuracy",
                mode="max",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=int(verbose),
            ),
            EarlyStopping(
                monitor="val_final_output_accuracy",
                mode="max",
                patience=8,
                restore_best_weights=True,
                verbose=int(verbose),
            ),
        ])
        y_train_fit = {k: y_train for k in losses.keys()}
        y_test_fit = {k: y_test for k in losses.keys()}

    elif arch == "multistream_paper":
        model = build_multistream_8_model(num_classes=num_classes, T=48)
        stream_names = [
            "out_body_coords", "out_hand_coords", "out_body_dist", "out_hand_dist",
            "out_lds_bc", "out_lds_hc", "out_lds_bd", "out_lds_hd",
        ]
        losses = {"final_output": "categorical_crossentropy", "out_meta": "categorical_crossentropy"}
        loss_weights = {"final_output": 1.0, "out_meta": 0.35}
        for s_name in stream_names:
            losses[s_name] = "categorical_crossentropy"
            loss_weights[s_name] = 0.125
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
            loss=losses,
            loss_weights=loss_weights,
            metrics={"final_output": "accuracy"},
        )
        callbacks.extend([
            ReduceLROnPlateau(
                monitor="val_final_output_accuracy",
                mode="max",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=int(verbose),
            ),
            EarlyStopping(
                monitor="val_final_output_accuracy",
                mode="max",
                patience=8,
                restore_best_weights=True,
                verbose=int(verbose),
            ),
        ])
        y_train_fit = {k: y_train for k in losses.keys()}
        y_test_fit = {k: y_test for k in losses.keys()}

    elif arch == "transformer":
        model = build_transformer_pro_model(
            num_classes=num_classes,
            max_frames=max_frames,
            num_features=225,
            num_blocks=num_blocks,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks.append(WarmupCosineDecayCallback(max_lr=lr, epochs=epochs, warmup_epochs=min(5, max(1, epochs // 5))))
        y_train_fit, y_test_fit = y_train, y_test

    elif arch == "gru":
        model = build_bigru_attention_model(
            num_classes=num_classes,
            max_frames=max_frames,
            num_features=225,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=["accuracy"],
        )
        callbacks.extend([
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=int(verbose)),
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=int(verbose)),
        ])
        y_train_fit, y_test_fit = y_train, y_test

    # 2b. Chargement des poids pré-entraînés si `resume_from` est spécifié
    resume_info = None
    if resume_from:
        resume_info = load_pretrained_weights_smart(model, resume_from, verbose=verbose)

    # 2c. Pondération équilibrée des échantillons (sample_weight) pour compenser la longue traîne
    # sans dupliquer les vidéos ni rallonger la durée des époques
    train_cls_idx = np.argmax(y_train, axis=-1)
    cls_counts = np.bincount(train_cls_idx, minlength=num_classes).astype(np.float32)
    cls_counts = np.maximum(cls_counts, 1.0)
    # Adoucissement en racine carrée : rééquilibre les classes rares sans déstabiliser le gradient
    cls_weights = np.sqrt(np.max(cls_counts) / cls_counts)
    cls_weights = cls_weights / np.mean(cls_weights)
    sample_weights_vec = cls_weights[train_cls_idx].astype(np.float32)

    # Sous Keras 3, `model.output_names` donne l'ordre exact des couches de sortie dans `model.outputs`
    if isinstance(y_train_fit, dict):
        out_layer_names = list(getattr(model, "output_names", [o._keras_history.operation.name for o in model.outputs]))
        y_train_fit = [y_train_fit[name] for name in out_layer_names]
        y_test_fit = [y_test_fit[name] for name in out_layer_names]
        sample_weight_fit: Any = [sample_weights_vec for _ in out_layer_names]
    else:
        sample_weight_fit = sample_weights_vec

    # 3. Entraînement
    n_train_samples = len(y_train)
    steps_per_epoch = int(np.ceil(n_train_samples / batch_size))
    if verbose:
        print(f"\nLancement de l'entraînement ({epochs} époques, {steps_per_epoch} steps/époque, batch_size={batch_size}, lr={lr})...")

    fit_verbose = 1 if verbose else 0
    if verbose and arch in ("multistream", "multistream_paper"):
        # Remplace la barre Keras de 380 caractères (14 sorties) par une barre compacte sur 1 ligne
        callbacks.insert(0, CompactProgressCallback(epochs=epochs, steps_per_epoch=steps_per_epoch))
        fit_verbose = 0

    history = model.fit(
        X_train,
        y_train_fit,
        sample_weight=sample_weight_fit,
        validation_data=(X_test, y_test_fit),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=fit_verbose,
    )

    # 4. Évaluation sur le jeu de test
    raw_preds = model.predict(X_test, batch_size=batch_size, verbose=0)
    final_probs = raw_preds[0] if isinstance(raw_preds, list) else raw_preds

    true_idx = np.argmax(y_test, axis=-1)
    pred_top1 = np.argmax(final_probs, axis=-1)
    top1_acc = float(np.mean(pred_top1 == true_idx))

    top3_indices = np.argsort(final_probs, axis=-1)[:, -3:]
    top3_acc = float(np.mean([t in top3 for t, top3 in zip(true_idx, top3_indices)]))

    # 5. Sauvegarde du modèle .keras et du fichier _classes.json
    model_dir = os.path.dirname(target_model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    model.save(target_model_path)

    classes_file = os.path.splitext(target_model_path)[0] + "_classes.json"
    with open(classes_file, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)

    elapsed_sec = round(time.time() - t0, 2)

    # Extraction de l'historique
    hist_dict = {k: [round(float(v), 4) for v in vals] for k, vals in history.history.items()}

    report_dict: Dict[str, Any] = {
        "training_info": {
            "architecture": arch,
            "model_name": model.name,
            "saved_model_path": target_model_path,
            "saved_classes_path": classes_file,
            "num_classes": num_classes,
            "epochs_requested": epochs,
            "epochs_completed": len(next(iter(history.history.values()))),
            "batch_size": batch_size,
            "learning_rate": lr,
            "augment_factor": augment_factor,
            "resumed_from": resume_info,
            "elapsed_sec": elapsed_sec,
        },
        "dataset_stats": data_stats,
        "evaluation": {
            "test_top1_accuracy": round(top1_acc, 4),
            "test_top1_accuracy_pct": round(top1_acc * 100.0, 2),
            "test_top3_accuracy": round(top3_acc, 4),
            "test_top3_accuracy_pct": round(top3_acc * 100.0, 2),
        },
        "classes": class_names,
        "history": hist_dict,
    }

    if output_json:
        out_dir = os.path.dirname(output_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        if verbose:
            print(f"Rapport d'entraînement exporté dans : '{output_json}'")

    if verbose:
        print("\n" + "=" * 70)
        print(f"BILAN D'ENTRAÎNEMENT | {arch.upper()} ({num_classes} classes)")
        print("=" * 70)
        print(f"Précision Test Top-1 : {report_dict['evaluation']['test_top1_accuracy_pct']:.2f}%")
        print(f"Précision Test Top-3 : {report_dict['evaluation']['test_top3_accuracy_pct']:.2f}%")
        print(f"Modèle sauvegardé    : {target_model_path}")
        print(f"Classes sauvegardées : {classes_file}")
        print(f"Durée totale         : {elapsed_sec:.1f}s")
        print("=" * 70)

    return report_dict


# =====================================================================
# 6. CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="train.py - API d'entraînement des modèles de reconnaissance de signes (SLR)"
    )
    parser.add_argument("-m", "--model", default="multistream",
                        help="Architecture à entraîner : 'multistream', 'multistream_paper', 'transformer', 'gru'")
    parser.add_argument("--dataset_dir", default="dataset",
                        help="Dossier du dataset LSFB (défaut: dataset ou test_LSFB/dataset)")
    parser.add_argument("--top_n", type=int, default=10,
                        help="Nombre de classes les plus fréquentes à entraîner si --words n'est pas fourni (défaut: 10)")
    parser.add_argument("--words", nargs="+", default=None,
                        help="Liste sélective de mots à entraîner (ex: --words OUI NON MERCI ou séparés par des virgules)")
    parser.add_argument("--words_file", default=None,
                        help="Fichier (.csv, .json ou .txt) contenant la liste sélective des mots à entraîner")
    parser.add_argument("--export_words_csv", nargs="?", const="lsfb_word_occurrences.csv", default=None,
                        help="Génère un fichier CSV recensant tous les mots du dataset et leur nombre d'occurrences")
    parser.add_argument("--max_samples", type=int, default=100,
                        help="Max échantillons par classe (défaut: 100, mettre 0 pour tout prendre)")
    parser.add_argument("--augment_factor", type=int, default=2,
                        help="Facteur d'augmentation 3D pour le Train (défaut: 2)")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Nombre d'époques d'entraînement (défaut: 30)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Taille des batchs (défaut: 32)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Taux d'apprentissage initial (auto par défaut selon l'architecture)")
    parser.add_argument("--max_frames", type=int, default=100,
                        help="Longueur max des séquences pour Transformer/GRU (défaut: 100)")
    parser.add_argument("--num_blocks", type=int, default=3,
                        help="Nombre de blocs d'attention pour Transformer (défaut: 3)")
    parser.add_argument("--noise_std", type=float, default=0.008,
                        help="Écart-type du bruit gaussien 3D (défaut: 0.008)")
    parser.add_argument("--rot_deg", type=float, default=5.0,
                        help="Angle max de rotation 3D aléatoire en degrés (défaut: 5.0)")
    parser.add_argument("--time_warp", type=float, default=0.10,
                        help="Intensité du Time Warping (défaut: 0.10)")
    parser.add_argument("--resume", default=None,
                        help="Chemin vers un modèle .keras déjà pré-entraîné pour reprendre l'entraînement ou faire du fine-tuning")
    parser.add_argument("--save_model", default=None,
                        help="Chemin de sauvegarde du modèle .keras compilé")
    parser.add_argument("-o", "--output", default=None,
                        help="Fichier JSON de rapport d'entraînement")
    parser.add_argument("--list_architectures", action="store_true",
                        help="Affiche la liste des architectures entraînables disponibles")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Mode silencieux")
    args = parser.parse_args()

    if args.list_architectures:
        archs = list_trainable_architectures()
        print("\n" + "=" * 95)
        print("ARCHITECTURES D'IA ENTRAÎNABLES DISPONIBLES (train.py)")
        print("=" * 95)
        print(f"{'Clé (--model)':<20} | {'LR défaut':<10} | {'Description'}")
        print("-" * 95)
        for k, v in archs.items():
            print(f"{k:<20} | {v['default_lr']:<10} | {v['description']}")
        print("=" * 95)
        return

    if args.export_words_csv:
        export_word_counts_csv(
            dataset_dir=args.dataset_dir,
            output_csv=args.export_words_csv,
            verbose=not args.quiet,
        )
        return

    max_samples = None if args.max_samples <= 0 else args.max_samples
    chosen_words = args.words_file if args.words_file else args.words

    train_model(
        architecture=args.model,
        dataset_dir=args.dataset_dir,
        top_n_classes=args.top_n,
        selected_words=chosen_words,
        resume_from=args.resume,
        max_samples_per_class=max_samples,
        augment_factor=args.augment_factor,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_frames=args.max_frames,
        num_blocks=args.num_blocks,
        noise_std=args.noise_std,
        rot_deg=args.rot_deg,
        time_warp=args.time_warp,
        save_model_path=args.save_model,
        output_json=args.output,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
