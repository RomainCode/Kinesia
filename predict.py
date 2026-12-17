"""
predict.py - API d'inférence et de reconnaissance de signes.

Rôle :
Prendre en entrée le dictionnaire (ou JSON) de segmentation issu de `segment.py` ainsi que
les coordonnées géométriques issues de `extract.py` (sans nécessiter de découpe vidéo .mp4),
et inférer les prédictions top-K pour chaque signe à l'aide d'un modèle d'IA interchangeable.

UTILISATION :
1. Comme LIBRAIRIE Python :
    ```python
    import extract
    import segment
    import predict

    coords = extract.extract_coordinates("ma_video.mp4")
    seg = segment.segment_video(coords)

    # Inférence avec le modèle multi-stream (ou "transformer", "gru")
    preds = predict.predict_signs(seg, coords, model="multistream")

    # Changement de modèle d'IA :
    preds_tf = predict.predict_signs(seg, coords, model="transformer")
    preds_gru = predict.predict_signs(seg, coords, model="gru")
    ```

2. En LIGNE DE COMMANDE :
    ```bash
    # À partir d'un JSON de segmentation (charge automatiquement les coordonnées associées)
    python predict.py bonjour-3_segments.json --model multistream -o predictions.json

    # En spécifiant explicitement le JSON de coordonnées et un autre modèle :
    python predict.py bonjour-3_segments.json --coords bonjour-3_coords.json --model transformer
    python predict.py bonjour-3_segments.json --model gru

    # Lister tous les modèles d'IA disponibles :
    python predict.py --list_models
    ```
"""

import os
import sys
import json
import argparse
from typing import Optional, Union, Dict, Any, List
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from extract import load_coordinates, NumpyEncoder
from segment import segment_video


# =====================================================================
# 1. REGISTRE DES MODÈLES D'IA ETUDIES
# =====================================================================

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "multistream_500": {
        "path": "test_LSFB/lsfb_multi_500_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_multi_500_nobottleneck_classes.json",
        "label": "Multi-Stream (500 mots)",
        "family": "Multi-Stream",
        "num_classes": 500,
        "top1_pct": 54.3,
        "top3_pct": 72.0,
        "web_selectable": True,
        "description": "Multi-Stream 12 flux (500 mots)"
    },
    "multistream_50": {
        "path": "test_LSFB/lsfb_multistream_50_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_multistream_50_nobottleneck_classes.json",
        "label": "Multi-Stream v1 (50 mots)",
        "family": "Multi-Stream",
        "num_classes": 50,
        "top1_pct": 56.2,
        "top3_pct": 77.1,
        "web_selectable": True,
        "description": "Multi-Stream 12 flux (50 mots, 20 époques)"
    },
    "transformer_500": {
        "path": "test_LSFB/lsfb_trans_500_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_trans_500_nobottleneck_classes.json",
        "label": "Transformer (500 mots)",
        "family": "Transformer",
        "num_classes": 500,
        "top1_pct": 51.0,
        "top3_pct": 69.6,
        "web_selectable": True,
        "description": "Transformer Pro (500 mots)"
    },
    "transformer_50": {
        "path": "test_LSFB/lsfb_trans_50_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_trans_50_nobottleneck_classes.json",
        "label": "Multi-Stream v2 (50 mots)",
        "family": "Multi-Stream",
        "num_classes": 50,
        "top1_pct": 70.1,
        "top3_pct": 87.6,
        "web_selectable": True,
        "description": "Multi-Stream 12 flux (50 mots, lsfb_trans_50_nobottleneck)"
    },
    "gru_500": {
        "path": "test_LSFB/lsfb_gru_500_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_gru_500_nobottleneck_classes.json",
        "label": "GRU (500 mots)",
        "family": "GRU",
        "num_classes": 500,
        "top1_pct": 44.1,
        "top3_pct": 64.4,
        "web_selectable": True,
        "description": "GRU Attention (500 mots)"
    },
    "gru_50": {
        "path": "test_LSFB/lsfb_gru_50_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_gru_50_nobottleneck_classes.json",
        "label": "GRU (50 mots)",
        "family": "GRU",
        "num_classes": 50,
        "top1_pct": 64.3,
        "top3_pct": 82.7,
        "web_selectable": True,
        "description": "GRU Attention (50 mots)"
    },
    "multistream_500_nobottleneck": {
        "path": "test_LSFB/lsfb_multistream_500_nobottleneck.keras",
        "classes": "test_LSFB/lsfb_multistream_500_nobottleneck_classes.json",
        "label": "Multi-Stream 500 (archive v1)",
        "family": "Multi-Stream",
        "num_classes": 500,
        "web_selectable": False,
        "description": "Multi-Stream Bimanuel 12 flux sans bottleneck (500 classes, v1)"
    },
    "multistream": {
        "path": "test_LSFB/lsfb_multistream_both_hands_model.keras",
        "classes": "test_LSFB/classes_200.json",
        "label": "Multi-Stream Bimanuel (historique)",
        "family": "Multi-Stream",
        "num_classes": 500,
        "web_selectable": False,
        "description": "Multi-Stream Bimanuel 12 flux"
    },
    "multistream_paper": {
        "path": "test_LSFB/lsfb_multistream_paper_model.keras",
        "classes": "test_LSFB/classes_50.json",
        "label": "Multi-Stream Papier 8 flux",
        "family": "Multi-Stream",
        "num_classes": 50,
        "web_selectable": False,
        "description": "Multi-Stream Papier 8 flux"
    },
    "transformer": {
        "path": "test_LSFB/lsfb_transformer_pro_model.keras",
        "classes": "test_LSFB/classes_50.json",
        "label": "Spatial-Temporal Transformer Pro",
        "family": "Transformer",
        "num_classes": 500,
        "web_selectable": False,
        "description": "Spatial-Temporal Transformer Pro"
    },
    "transformer_base": {
        "path": "test_LSFB/lsfb_transformer_model.keras",
        "classes": "test_LSFB/classes_10.json",
        "label": "Transformer Standard (10 mots)",
        "family": "Transformer",
        "num_classes": 10,
        "web_selectable": False,
        "description": "Transformer Standard"
    },
    "gru": {
        "path": "test_LSFB/lsfb_gru_model.keras",
        "classes": "test_LSFB/classes_50.json",
        "label": "Bi-GRU Résiduel (historique)",
        "family": "Bi-GRU",
        "num_classes": 50,
        "web_selectable": False,
        "description": "Bidirectional GRU Résiduel avec LayerNorm"
    }
}

MODEL_ALIASES: Dict[str, str] = {
    "multi_500": "multistream_500",
    "nobottleneck": "multistream_500",
    "lsfb_multi_500_nobottleneck": "multistream_500",
    "lsfb_multistream_500_nobottleneck": "multistream_500_nobottleneck",
    "lsfb_multistream_50_nobottleneck": "multistream_50",
    "trans_500": "transformer_500",
    "lsfb_trans_500_nobottleneck": "transformer_500",
    "trans_50": "transformer_50",
    "lsfb_trans_50_nobottleneck": "transformer_50",
    "lsfb_gru_500_nobottleneck": "gru_500",
    "lsfb_gru_50_nobottleneck": "gru_50",
    "multistream_12": "multistream",
    "both_hands": "multistream",
    "multistream_8": "multistream_paper",
    "paper": "multistream_paper",
    "transformer_pro": "transformer",
    "bi_gru": "gru"
}


def list_available_models() -> Dict[str, Dict[str, Any]]:
    """Retourne un dictionnaire décrivant tous les modèles d'IA enregistrés et leur disponibilité."""
    info = {}
    for key, spec in MODEL_REGISTRY.items():
        exists = os.path.exists(spec["path"])
        info[key] = {
            "model_key": key,
            "label": spec.get("label", key),
            "family": spec.get("family", ""),
            "num_classes": spec.get("num_classes"),
            "top1_pct": spec.get("top1_pct"),
            "top3_pct": spec.get("top3_pct"),
            "web_selectable": bool(spec.get("web_selectable", False)),
            "path": spec["path"],
            "available": exists,
            "default_classes": spec["classes"],
            "description": spec["description"]
        }
    return info


def resolve_model_spec(model_key_or_path: str, classes_path: Optional[str] = None) -> Dict[str, Any]:
    """Résout un nom de modèle ('multistream', 'transformer', 'gru') ou un chemin .keras direct."""
    normalized_key = MODEL_ALIASES.get(model_key_or_path.lower(), model_key_or_path.lower())

    if normalized_key in MODEL_REGISTRY:
        spec = MODEL_REGISTRY[normalized_key]
        resolved_path = spec["path"]
        resolved_classes = classes_path or spec["classes"]
        model_key = normalized_key
    else:
        resolved_path = model_key_or_path
        resolved_classes = classes_path
        model_key = os.path.splitext(os.path.basename(model_key_or_path))[0]

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(
            f"Modèle Keras introuvable : '{resolved_path}'. "
            f"Modèles disponibles : {list(MODEL_REGISTRY.keys())}"
        )

    return {
        "model_key": model_key,
        "model_path": resolved_path,
        "classes_path": resolved_classes
    }


# =====================================================================
# 2. COUCHES PERSONNALISÉES KERAS & DESCRIPTEURS GÉOMÉTRIQUES
# =====================================================================

class ComputeMask(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.reduce_any(tf.not_equal(inputs, 0.0), axis=-1)


class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, max_frames=100, embed_dim=225, **kwargs):
        super().__init__(**kwargs)
        self.max_frames = max_frames
        self.embed_dim = embed_dim
        self.pos_emb = tf.keras.layers.Embedding(input_dim=max_frames, output_dim=embed_dim)

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[1], delta=1)
        return x + self.pos_emb(positions)


class MaskedAveragePooling(tf.keras.layers.Layer):
    def call(self, inputs):
        x, mask = inputs
        mask_float = tf.cast(mask, tf.float32)
        mask_expanded = tf.expand_dims(mask_float, -1)
        x_masked = x * mask_expanded
        sum_x = tf.reduce_sum(x_masked, axis=1)
        count = tf.maximum(tf.reduce_sum(mask_expanded, axis=1), 1.0)
        return sum_x / count


class ExpandAttentionMask(tf.keras.layers.Layer):
    def call(self, mask):
        return tf.expand_dims(tf.expand_dims(mask, 1), 1)


class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, units=128, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.supports_masking = True

    def build(self, input_shape):
        feat_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="att_weight", shape=(feat_dim, self.units),
            initializer="glorot_uniform", trainable=True
        )
        self.b = self.add_weight(
            name="att_bias", shape=(self.units,),
            initializer="zeros", trainable=True
        )
        self.u = self.add_weight(
            name="att_context", shape=(self.units,),
            initializer="glorot_uniform", trainable=True
        )
        super().build(input_shape)

    def call(self, inputs, mask=None):
        score = tf.tanh(tf.tensordot(inputs, self.W, axes=[[2], [0]]) + self.b)
        attention_weights = tf.tensordot(score, self.u, axes=[[2], [0]])
        if mask is not None:
            mask = tf.cast(mask, dtype=attention_weights.dtype)
            attention_weights = attention_weights + (1.0 - mask) * (-1e9)
        attention_weights = tf.nn.softmax(attention_weights, axis=1)
        return tf.reduce_sum(inputs * tf.expand_dims(attention_weights, -1), axis=1)

    def compute_mask(self, inputs, mask=None):
        return None

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


CUSTOM_OBJECTS = {
    "PositionalEmbedding": PositionalEmbedding,
    "ComputeMask": ComputeMask,
    "MaskedAveragePooling": MaskedAveragePooling,
    "ExpandAttentionMask": ExpandAttentionMask,
    "TemporalAttention": TemporalAttention,
    "Custom>TemporalAttention": TemporalAttention
}

BODY_LINES_12 = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (2, 5),
    (9, 10), (0, 11), (0, 12), (23, 24), (1, 4), (7, 8)
]

# Topologie 12 articulations du haut du corps et 7 droites (modèle papier 8 flux)
UPPER_BODY_12_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 9, 10, 7]
BODY_LINES_7_PAPER = [
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (7, 8), (0, 1)
]

HAND_LINES_6 = [
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20), (5, 17)
]


def heron_distance(j1: np.ndarray, j2: np.ndarray, j3: np.ndarray) -> np.ndarray:
    """Calcule la distance orthogonale d'un point j1 à la droite (j2, j3) via la formule de Héron."""
    d12 = np.linalg.norm(j1 - j2, axis=-1)
    d23 = np.linalg.norm(j2 - j3, axis=-1)
    d31 = np.linalg.norm(j3 - j1, axis=-1)

    s = 0.5 * (d12 + d23 + d31)
    area_sq = np.maximum(s * (s - d12) * (s - d23) * (s - d31), 0.0)
    denom = np.where(d23 < 1e-6, 1e-6, d23)
    dist = (2.0 * np.sqrt(area_sq)) / denom
    return np.where(d23 < 1e-6, 0.0, dist)


def compute_joint_line_distances(coords_seq: np.ndarray, lines_def: list) -> np.ndarray:
    """Calcule les distances de chaque articulation aux droites de référence."""
    distances = []
    for (idx_j2, idx_j3) in lines_def:
        j2 = coords_seq[:, idx_j2:idx_j2 + 1, :]
        j3 = coords_seq[:, idx_j3:idx_j3 + 1, :]
        distances.append(heron_distance(coords_seq, j2, j3))
    return np.concatenate(distances, axis=-1).astype(np.float32)


def resample_sequence(data: np.ndarray, target_frames: int = 48) -> np.ndarray:
    """Rééchantillonne temporellement une séquence 3D à `target_frames` frames."""
    T = data.shape[0]
    if T == 0:
        return np.zeros((target_frames,) + data.shape[1:], dtype=np.float32)
    if T == 1:
        return np.repeat(data, target_frames, axis=0).astype(np.float32)
    if T == target_frames:
        return data.astype(np.float32)

    orig_idx = np.linspace(0, 1, T)
    target_idx = np.linspace(0, 1, target_frames)
    flat = data.reshape(T, -1)
    res = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for i in range(flat.shape[1]):
        res[:, i] = np.interp(target_idx, orig_idx, flat[:, i])
    return res.reshape((target_frames,) + data.shape[1:])


def compute_lds_descriptor(sequence: np.ndarray, descriptor_dim: int = 128) -> np.ndarray:
    """
    Calcule le descripteur dynamique LDS sur une pyramide temporelle à 7 segments
    en agrégeant l'intégralité des articulations (au lieu de tronquer aux 4 premières coordonnées).
    """
    T, D = sequence.shape
    segments = [
        sequence,
        sequence[:T // 2],
        sequence[T // 2:],
        sequence[:T // 4],
        sequence[T // 4:T // 2],
        sequence[T // 2:3 * T // 4],
        sequence[3 * T // 4:]
    ]

    def _pool_dim(vec: np.ndarray, k: int = 4) -> np.ndarray:
        """Agrège uniformément toutes les dimensions `D` en `k` sous-groupes articulaires."""
        if len(vec) <= k:
            return np.pad(vec, (0, k - len(vec))).astype(np.float32)
        splits = np.array_split(vec, k)
        return np.array([float(np.mean(s)) for s in splits], dtype=np.float32)

    features = []
    for seg in segments:
        if len(seg) < 2:
            continue
        seg = seg.astype(np.float32)
        mean_val = np.mean(seg, axis=0)
        std_val = np.std(seg, axis=0)
        velocity = np.diff(seg, axis=0)
        vel_mean = np.mean(velocity, axis=0)
        vel_std = np.std(velocity, axis=0)
        try:
            _, s, _ = np.linalg.svd(seg - mean_val, full_matrices=False)
            top_sv = s[:4] if len(s) >= 4 else np.pad(s, (0, 4 - len(s)))
        except np.linalg.LinAlgError:
            top_sv = np.zeros(4, dtype=np.float32)
        features.extend([
            _pool_dim(mean_val, 4),
            _pool_dim(std_val, 4),
            _pool_dim(vel_mean, 4),
            _pool_dim(vel_std, 4),
            top_sv.astype(np.float32),
        ])

    if not features:
        return np.zeros(descriptor_dim, dtype=np.float32)

    concat_desc = np.concatenate([f.flatten() for f in features])
    norm = np.linalg.norm(concat_desc)
    if norm > 1e-6:
        concat_desc = concat_desc / norm
    if len(concat_desc) < descriptor_dim:
        concat_desc = np.pad(concat_desc, (0, descriptor_dim - len(concat_desc)))
    else:
        concat_desc = concat_desc[:descriptor_dim]
    return concat_desc.astype(np.float32)


def extract_multistream_12_features(f_225: np.ndarray) -> Dict[str, np.ndarray]:
    """Transforme une tranche `(T, 225)` en dictionnaire de 12 flux Multi-Stream bimanuel."""
    T = f_225.shape[0]
    body_norm = f_225[:, :99].reshape(T, 33, 3)
    lh_norm = f_225[:, 99:162].reshape(T, 21, 3)
    rh_norm = f_225[:, 162:225].reshape(T, 21, 3)

    lh_rel = lh_norm - lh_norm[:, 0:1, :]
    rh_rel = rh_norm - rh_norm[:, 0:1, :]

    body_48 = resample_sequence(body_norm, target_frames=48)
    rh_48 = resample_sequence(rh_rel, target_frames=48)
    lh_48 = resample_sequence(lh_rel, target_frames=48)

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
        "in_lds_lhd": compute_lds_descriptor(lhd_feat, 128)
    }


def extract_multistream_8_features(f_225: np.ndarray) -> Dict[str, np.ndarray]:
    """Transforme une tranche `(T, 225)` en dictionnaire de 8 flux Multi-Stream (papier : 12 joints corps, 7 droites)."""
    T = f_225.shape[0]
    body_33 = f_225[:, :99].reshape(T, 33, 3)
    body_12 = body_33[:, UPPER_BODY_12_INDICES, :]
    lh_norm = f_225[:, 99:162].reshape(T, 21, 3)
    rh_norm = f_225[:, 162:225].reshape(T, 21, 3)

    lh_rel = lh_norm - lh_norm[:, 0:1, :]
    rh_rel = rh_norm - rh_norm[:, 0:1, :]
    hand_rel = rh_rel if np.any(rh_rel != 0) else lh_rel

    body_48 = resample_sequence(body_12, target_frames=48)
    hand_48 = resample_sequence(hand_rel, target_frames=48)

    bc_feat = body_48.reshape(48, -1)  # (48, 36)
    hc_feat = hand_48.reshape(48, -1)  # (48, 63)
    bd_feat = compute_joint_line_distances(body_48, BODY_LINES_7_PAPER)  # (48, 84)
    hd_feat = compute_joint_line_distances(hand_48, HAND_LINES_6)        # (48, 126)

    return {
        "in_body_coords": bc_feat,
        "in_hand_coords": hc_feat,
        "in_body_dist": bd_feat,
        "in_hand_dist": hd_feat,
        "in_lds_bc": compute_lds_descriptor(bc_feat, 128),
        "in_lds_hc": compute_lds_descriptor(hc_feat, 128),
        "in_lds_bd": compute_lds_descriptor(bd_feat, 128),
        "in_lds_hd": compute_lds_descriptor(hd_feat, 128)
    }


def load_classes(classes_path: Optional[str] = None, model_path: Optional[str] = None, num_classes: int = 50) -> List[str]:
    """Charge automatiquement le vocabulaire correspondant au modèle."""
    if classes_path and os.path.exists(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if len(loaded) == num_classes:
            return loaded

    if model_path:
        model_classes = os.path.splitext(model_path)[0] + "_classes.json"
        if os.path.exists(model_classes) and os.path.getsize(model_classes) > 0:
            with open(model_classes, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if len(loaded) == num_classes:
                return loaded

    default_path = os.path.join("test_LSFB", f"classes_{num_classes}.json")
    if os.path.exists(default_path) and os.path.getsize(default_path) > 0:
        with open(default_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if classes_path and os.path.exists(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            return json.load(f)

    return [f"SIGNE_{i}" for i in range(num_classes)]


# =====================================================================
# 3. ADAPTATEUR UNIVERSEL DE MODÈLES D'IA
# =====================================================================

class SignPredictor:
    """
    Encapsule n'importe quel modèle Keras du projet (`multistream`, `transformer`, `gru`)
    et adapte automatiquement les séquences de coordonnées 3D `(T, 225)` au format d'entrée attendu.
    """

    def __init__(self, model: str = "multistream", classes_path: Optional[str] = None, max_frames: int = 100):
        spec = resolve_model_spec(model, classes_path=classes_path)
        self.model_key = spec["model_key"]
        self.model_path = spec["model_path"]
        self.max_frames = max_frames

        try:
            self.keras_model = tf.keras.models.load_model(self.model_path, custom_objects=CUSTOM_OBJECTS, compile=False)
        except Exception:
            self.keras_model = tf.keras.models.load_model(self.model_path, compile=False)

        self.is_multistream = isinstance(self.keras_model.inputs, list) and len(self.keras_model.inputs) > 1
        self.num_inputs = len(self.keras_model.inputs) if self.is_multistream else 1

        if isinstance(self.keras_model.outputs, list):
            self.num_classes = int(self.keras_model.outputs[0].shape[-1])
        else:
            self.num_classes = int(self.keras_model.output_shape[-1])

        if self.num_inputs == 12:
            self.architecture = "multistream_12_both_hands"
        elif self.num_inputs == 8:
            self.architecture = "multistream_8_paper"
        else:
            # Détermine la longueur de séquence attendue par le modèle séquentiel (Transformer ou GRU)
            in_shape = self.keras_model.input_shape
            if isinstance(in_shape, list):
                in_shape = in_shape[0]
            if len(in_shape) >= 2 and in_shape[1] is not None:
                self.max_frames = int(in_shape[1])
            self.architecture = "sequential_225d"

        self.classes = load_classes(
            classes_path=spec["classes_path"],
            model_path=self.model_path,
            num_classes=self.num_classes
        )

        # Graphe compilé TensorFlow pour inférence temps réel basse latence
        # (évite la surcharge de création de tf.data.Dataset de keras_model.predict() sur petits batchs)
        self._input_names = [inp.name.split(":")[0] for inp in self.keras_model.inputs] if self.is_multistream else []

        @tf.function(reduce_retracing=True)
        def _fast_forward(x):
            out = self.keras_model(x, training=False)
            if isinstance(out, (list, tuple)):
                return out[0]
            return out

        self._fast_forward = _fast_forward

    def _run_forward_batched(self, x_data: Union[Dict[str, np.ndarray], np.ndarray], n_samples: int, batch_size: int) -> np.ndarray:
        """Exécute l'inférence via le graphe compilé `_fast_forward` par lots de `batch_size`."""
        chunks: List[np.ndarray] = []
        for start in range(0, n_samples, batch_size):
            end = min(n_samples, start + batch_size)
            if isinstance(x_data, dict):
                batch_in = [tf.convert_to_tensor(x_data[name][start:end], dtype=tf.float32) for name in self._input_names]
            else:
                batch_in = tf.convert_to_tensor(x_data[start:end], dtype=tf.float32)
            probs = self._fast_forward(batch_in).numpy()
            chunks.append(np.asarray(probs, dtype=np.float32))
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def predict_sequences(self, sequences_225: List[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """Exécute l'inférence batch basse latence sur une liste de séquences `(T_i, 225)`."""
        if not sequences_225:
            return np.zeros((0, self.num_classes), dtype=np.float32)

        n_samples = len(sequences_225)
        if self.is_multistream:
            if self.num_inputs == 12:
                streams_list = [extract_multistream_12_features(seq) for seq in sequences_225]
            elif self.num_inputs == 8:
                streams_list = [extract_multistream_8_features(seq) for seq in sequences_225]
            else:
                raise ValueError(f"Nombre d'entrées Multi-Stream non supporté : {self.num_inputs}")

            X_inputs = {
                k: np.array([s[k] for s in streams_list], dtype=np.float32)
                for k in streams_list[0].keys()
            }
            return self._run_forward_batched(X_inputs, n_samples=n_samples, batch_size=batch_size)

        # Modèle séquentiel (Transformer / Transformer Pro / Bi-GRU)
        X = pad_sequences(
            sequences_225,
            maxlen=self.max_frames,
            dtype="float32",
            padding="post",
            truncating="post"
        )
        return self._run_forward_batched(X, n_samples=n_samples, batch_size=batch_size)


# =====================================================================
# 4. API PRINCIPALE D'INFÉRENCE SUR DICT / JSON DE SEGMENTATION
# =====================================================================

def predict_signs(
    segmentation_source: Union[Dict[str, Any], str],
    coordinates_source: Optional[Union[Dict[str, Any], str]] = None,
    model: str = "multistream",
    classes_path: Optional[str] = None,
    padding_frames: int = 5,
    top_k: int = 3,
    output_json: Optional[str] = None,
    use_cache: bool = True,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Infère les prédictions de signes directement à partir du dict/JSON de segmentation
    et du dict/JSON de coordonnées géométriques.

    Paramètres :
    -----------
    segmentation_source : Union[Dict[str, Any], str]
        Dictionnaire retourné par `segment.segment_video(...)`, chemin vers un fichier JSON
        de segmentation, ou chemin direct vers une vidéo (.mp4).
    coordinates_source : Optional[Union[Dict[str, Any], str]]
        Dictionnaire retourné par `extract.extract_coordinates(...)` ou chemin vers le fichier
        JSON / .pkl de coordonnées. Si None, est résolu automatiquement via `video_info.file_path`.
    model : str
        Nom court du modèle dans `MODEL_REGISTRY` (`"multistream"`, `"multistream_paper"`,
        `"transformer"`, `"transformer_base"`, `"gru"`) ou chemin vers un fichier `.keras`.
    classes_path : Optional[str]
        Chemin optionnel vers le fichier JSON des classes.
    padding_frames : int
        Nombre de frames ajoutées avant et après chaque segment lors du découpage matriciel (défaut: 5).
    top_k : int
        Nombre de meilleures prédictions retournées par signe (défaut: 3).
    output_json : Optional[str]
        Si spécifié, sauvegarde le dictionnaire de résultats dans ce fichier JSON.
    use_cache : bool
        Si True, utilise le cache `.landmarks.pkl` lors de la résolution des coordonnées.
    verbose : bool
        Affiche l'avancement et le tableau récapitulatif dans la console si True.

    Retourne :
    ---------
    Dict[str, Any] : Dictionnaire standardisé contenant `video_info`, `model_info`, `summary` et `predictions`.
    """
    # 1. Chargement ou exécution de la segmentation
    if isinstance(segmentation_source, dict):
        seg_dict = segmentation_source
    elif isinstance(segmentation_source, str):
        if not os.path.exists(segmentation_source):
            raise FileNotFoundError(f"Source de segmentation introuvable : '{segmentation_source}'")
        ext = os.path.splitext(segmentation_source)[1].lower()
        if ext == ".json":
            with open(segmentation_source, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            # Vérifie s'il s'agit d'un JSON de coordonnées plutôt que de segmentation
            if "kinematic_tracks" in loaded and "signs" not in loaded:
                if coordinates_source is None:
                    coordinates_source = loaded
                seg_dict = segment_video(loaded, verbose=verbose)
            else:
                seg_dict = loaded
        else:
            # C'est directement une vidéo
            seg_dict = segment_video(segmentation_source, use_cache=use_cache, verbose=verbose)
    else:
        raise TypeError("segmentation_source doit être un dict ou un chemin de fichier str.")

    v_info = seg_dict.get("video_info", {})
    signs_list = seg_dict.get("signs", [])

    # 2. Résolution des coordonnées géométriques 3D (features_225)
    if coordinates_source is not None:
        coords_dict = load_coordinates(
            source=coordinates_source,
            require_full_skeleton=True,
            use_cache=use_cache,
            verbose=verbose
        )
    else:
        video_path = v_info.get("file_path") or v_info.get("file_name")
        if not video_path or not os.path.exists(video_path):
            raise ValueError(
                "Impossible de résoudre automatiquement la source de coordonnées. "
                "Veuillez fournir `coordinates_source` (dict ou fichier JSON)."
            )
        coords_dict = load_coordinates(
            source=video_path,
            require_full_skeleton=True,
            use_cache=use_cache,
            verbose=verbose
        )

    features_225 = coords_dict.get("features_225")
    if features_225 is None:
        raise RuntimeError("Les coordonnées fournies ne contiennent pas le tenseur complet `features_225` (T, 225).")
    features_225 = np.asarray(features_225, dtype=np.float32)
    total_frames = len(features_225)

    # 3. Chargement du modèle d'IA interchangeable
    if verbose:
        print(f"Chargement du modèle d'IA : '{model}'...")
    predictor = SignPredictor(model=model, classes_path=classes_path)
    if verbose:
        print(f"  > Architecture : {predictor.architecture} | Vocabulaire : {len(predictor.classes)} classes")

    # 4. Découpage en mémoire des séquences de coordonnées pour chaque signe
    sequences_batch: List[np.ndarray] = []
    valid_signs_meta: List[Dict[str, Any]] = []

    for sign in signs_list:
        s_f = int(sign["start_frame"])
        e_f = int(sign["end_frame"])
        pad_s = max(0, s_f - padding_frames)
        pad_e = min(total_frames, e_f + padding_frames)

        seq_slice = features_225[pad_s:pad_e]
        if len(seq_slice) == 0:
            continue

        sequences_batch.append(seq_slice)
        valid_signs_meta.append({
            "sign": sign,
            "padded_start_frame": int(pad_s),
            "padded_end_frame": int(pad_e),
            "num_frames_used": int(len(seq_slice))
        })

    # 5. Inférence batch
    probs_matrix = predictor.predict_sequences(sequences_batch)

    predictions_out: List[Dict[str, Any]] = []
    top1_confidences: List[float] = []

    for meta, probs in zip(valid_signs_meta, probs_matrix):
        s = meta["sign"]
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_preds = []
        for rank, c_idx in enumerate(top_indices, start=1):
            conf = float(probs[c_idx])
            label = predictor.classes[c_idx] if c_idx < len(predictor.classes) else f"CLASSE_{c_idx}"
            top_preds.append({
                "rank": rank,
                "sign": label,
                "class_id": int(c_idx),
                "confidence": round(conf, 4),
                "confidence_pct": round(conf * 100.0, 2)
            })

        if top_preds:
            top1_confidences.append(top_preds[0]["confidence"])

        predictions_out.append({
            "sign_id": s["sign_id"],
            "start_frame": s["start_frame"],
            "end_frame": s["end_frame"],
            "padded_start_frame": meta["padded_start_frame"],
            "padded_end_frame": meta["padded_end_frame"],
            "start_time": s["start_time"],
            "end_time": s["end_time"],
            "duration": s["duration"],
            "dominant_hand": s.get("dominant_hand", "both"),
            "avg_energy": s.get("avg_energy", 0.0),
            "top_predictions": top_preds
        })

    mean_conf = round(float(np.mean(top1_confidences)), 4) if top1_confidences else 0.0

    result_dict: Dict[str, Any] = {
        "video_info": v_info,
        "model_info": {
            "model_key": predictor.model_key,
            "model_name": os.path.basename(predictor.model_path),
            "model_path": predictor.model_path,
            "architecture": predictor.architecture,
            "vocabulary_size": len(predictor.classes)
        },
        "summary": {
            "total_signs_predicted": len(predictions_out),
            "padding_frames": padding_frames,
            "top_k": top_k,
            "mean_top1_confidence": mean_conf
        },
        "predictions": predictions_out
    }

    if output_json:
        out_dir = os.path.dirname(output_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        if verbose:
            print(f"Prédictions exportées dans : '{output_json}'")

    return result_dict


# =====================================================================
# 5. CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="predict.py - API d'inférence de signes à modèles d'IA interchangeables"
    )
    parser.add_argument("segmentation_source", nargs="?", default=None,
                        help="Fichier JSON de segmentation (segment.py) ou vidéo (.mp4)")
    parser.add_argument("--coords", default=None,
                        help="Fichier JSON ou .pkl de coordonnées géométriques (extract.py)")
    parser.add_argument("-m", "--model", default="multistream",
                        help="Modèle d'IA : 'multistream', 'multistream_paper', 'transformer', 'transformer_base', 'gru' ou chemin .keras")
    parser.add_argument("-c", "--classes", default=None,
                        help="Fichier JSON des classes (auto-détecté par défaut)")
    parser.add_argument("-o", "--output", default=None,
                        help="Fichier JSON de sortie (défaut: <nom>_predictions_<model>.json)")
    parser.add_argument("--padding_frames", type=int, default=5,
                        help="Frames de contexte ajoutées avant/après chaque segment (défaut: 5)")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Nombre de prédictions par signe (défaut: 3)")
    parser.add_argument("--list_models", action="store_true",
                        help="Affiche la liste de tous les modèles d'IA interchangeables disponibles")
    parser.add_argument("--stdout", action="store_true",
                        help="Affiche le JSON directement sur stdout")
    parser.add_argument("--no_save", action="store_true",
                        help="Ne sauvegarde pas de fichier JSON sur disque")
    parser.add_argument("--no_cache", action="store_true",
                        help="Désactive l'utilisation du cache de coordonnées")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Mode silencieux")
    args = parser.parse_args()

    if args.list_models:
        models_info = list_available_models()
        print("\n" + "=" * 95)
        print("MODÈLES D'IA INTERCHANGEABLES DISPONIBLES")
        print("=" * 95)
        print(f"{'Clé (--model)':<20} | {'Dispo':<6} | {'Description'}")
        print("-" * 95)
        for k, v in models_info.items():
            status = "OUI" if v["available"] else "NON"
            print(f"{k:<20} | {status:<6} | {v['description']}")
        print("=" * 95)
        return

    if not args.segmentation_source:
        parser.error("Veuillez fournir 'segmentation_source' (JSON de segmentation ou vidéo) ou utiliser --list_models.")

    if args.no_save or args.stdout:
        target_json = args.output if (args.output and not args.no_save) else None
    else:
        base_name = os.path.splitext(os.path.basename(args.segmentation_source))[0]
        base_name = base_name.replace("_segments", "").replace("_coords", "")
        model_tag = os.path.splitext(os.path.basename(args.model))[0]
        target_json = args.output or f"{base_name}_predictions_{model_tag}.json"

    is_verbose = not args.quiet and not args.stdout

    res = predict_signs(
        segmentation_source=args.segmentation_source,
        coordinates_source=args.coords,
        model=args.model,
        classes_path=args.classes,
        padding_frames=args.padding_frames,
        top_k=args.top_k,
        output_json=target_json,
        use_cache=not args.no_cache,
        verbose=is_verbose
    )

    if is_verbose:
        m_info = res["model_info"]
        summary = res["summary"]
        print("\n" + "=" * 95)
        print(f"RÉSULTATS D'INFÉRENCE | Modèle : {m_info['model_key']} ({m_info['architecture']})")
        print("=" * 95)
        print(f"{'Signe':<8} | {'Temps (s)':<16} | {'Top 1 (Confiance)':<28} | {'Top 2':<20} | {'Top 3'}")
        print("-" * 95)
        for p in res["predictions"][:20]:
            t_span = f"{p['start_time']:5.2f}s -> {p['end_time']:5.2f}s"
            tops = p["top_predictions"]
            t1 = f"{tops[0]['sign']} ({tops[0]['confidence_pct']:.1f}%)" if len(tops) > 0 else "-"
            t2 = f"{tops[1]['sign']} ({tops[1]['confidence_pct']:.1f}%)" if len(tops) > 1 else "-"
            t3 = f"{tops[2]['sign']} ({tops[2]['confidence_pct']:.1f}%)" if len(tops) > 2 else "-"
            print(f"#{p['sign_id']:<7} | {t_span:<16} | {t1:<28} | {t2:<20} | {t3}")
        if len(res["predictions"]) > 20:
            print(f"... et {len(res['predictions']) - 20} autres signes prédits.")
        print("-" * 95)
        print(f"Total signes : {summary['total_signs_predicted']} | Confiance Top-1 moyenne : {summary['mean_top1_confidence']*100:.1f}%")
        print("=" * 95)

    if args.stdout:
        print(json.dumps(res, indent=2, ensure_ascii=False, cls=NumpyEncoder))


if __name__ == "__main__":
    main()
