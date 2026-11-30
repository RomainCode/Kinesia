# Module `predict.py`

Le module [`predict.py`](file:///c:/Users/romai/Documents/LSF-prog/predict.py) réalise la **troisième étape** du pipeline : la reconnaissance des signes isolés.

Il repose sur deux principes :
1. **Aucun besoin de découper des fichiers vidéo `.mp4`** : il prend directement en entrée le `dict` (ou `.json`) de segmentation issu de [`segment.py`](../segmentation/segment_api.md) et le `dict` (ou `.json` / `.pkl`) de coordonnées issu de [`extract.py`](../segmentation/engine.md), puis découpe en mémoire les tranches `[start_frame - padding : end_frame + padding]`.
2. **Modèles d'IA interchangeables** : le paramètre `model` permet de changer d'architecture en une seule instruction (`"multistream"`, `"multistream_paper"`, `"transformer"`, `"transformer_base"`, `"gru"` ou chemin `.keras`).

---

## 1. Schéma du pipeline d'inférence

```mermaid
flowchart TD
    S["Dict / JSON de segmentation<br/>(segment.py)"] --> SL["Découpage matriciel en mémoire<br/>features_225[start - pad : end + pad]"]
    C["Dict / JSON de coordonnées<br/>(extract.py)"] --> SL
    
    SL --> SP["SignPredictor (adaptateur universel)"]
    
    subgraph "Modèles d'IA interchangeables (MODEL_REGISTRY)"
        SP --> M1["model='multistream'<br/>12 flux : corps 33 + 2 mains + Héron + LDS"]
        SP --> M2["model='multistream_paper'<br/>8 flux : haut du corps 12 + main dom."]
        SP --> M3["model='transformer' / 'transformer_base'<br/>Séquence masquée (100, 225)"]
        SP --> M4["model='gru'<br/>Bi-GRU résiduel + TemporalAttention"]
    end
    
    M1 & M2 & M3 & M4 --> OUT["Dict Python et export JSON<br/>Prédictions Top-K et scores de confiance"]
```

---

## 2. Registre des modèles interchangeables

| Clé (`model=...`) | Alias acceptés | Fichier `.keras` | Classes | Description |
| :--- | :--- | :--- | :---: | :--- |
| **`"multistream"`** | `"both_hands"`, `"multistream_12"` | `test_LSFB/lsfb_multistream_both_hands_model.keras` | 200 | Multi-Stream bimanuel à 12 flux (coordonnées 3D + distances de Héron + pyramide LDS) |
| **`"multistream_paper"`** | `"paper"`, `"multistream_8"` | `test_LSFB/lsfb_multistream_paper_model.keras` | 50 | Multi-Stream papier à 8 flux (12 joints haut du corps + main dominante) |
| **`"transformer"`** | `"transformer_pro"` | `test_LSFB/lsfb_transformer_pro_model.keras` | 50 | Spatial-Temporal Transformer Pro (225 dims, attention multi-têtes masquée) |
| **`"transformer_base"`** | - | `test_LSFB/lsfb_transformer_model.keras` | 10 | Transformer standard (225 dims) |
| **`"gru"`** | `"bi_gru"` | `test_LSFB/lsfb_gru_model.keras` | 50 | Bi-GRU résiduel avec `TemporalAttention` (225 dims) |

---

## 3. Utilisation en Python

```python
import extract
import segment
import predict

# 1. Extraire les coordonnées et segmenter en mémoire
coords = extract.extract_coordinates("bonjour-3.mp4")
seg = segment.segment_video(coords)

# 2. Exécuter l'inférence avec le modèle souhaité
preds_ms  = predict.predict_signs(seg, coords, model="multistream", padding_frames=5, top_k=3)
preds_tf  = predict.predict_signs(seg, coords, model="transformer", padding_frames=5, top_k=3)
preds_gru = predict.predict_signs(seg, coords, model="gru", padding_frames=5, top_k=3)
```

---

## 4. Utilisation en ligne de commande

```bash
# Lister tous les modèles d'IA disponibles
python predict.py --list_models

# Inférence à partir des fichiers JSON de segmentation et de coordonnées
python predict.py bonjour_segments.json --coords bonjour_coords.json --model multistream -o predictions_ms.json
python predict.py bonjour_segments.json --coords bonjour_coords.json --model transformer -o predictions_tf.json
python predict.py bonjour_segments.json --coords bonjour_coords.json --model gru -o predictions_gru.json
```

### Options CLI

| Option | Description | Défaut |
| :--- | :--- | :---: |
| `segmentation_source` | Fichier JSON de segmentation (`segment.py`) ou vidéo (`.mp4`) | *Obligatoire* |
| `--coords` | Fichier JSON ou `.pkl` de coordonnées (`extract.py`) | Auto-résolu |
| `-m`, `--model` | Clé du modèle (`multistream`, `transformer`, `gru`, etc.) ou chemin `.keras` | `multistream` |
| `-c`, `--classes` | Fichier JSON des classes | Auto-détecté |
| `-o`, `--output` | Fichier JSON de sortie | `<nom>_predictions_<model>.json` |
| `--padding_frames` | Nombre de frames ajoutées avant et après chaque segment | `5` |
| `--top_k` | Nombre de prédictions retournées par signe | `3` |
| `--list_models` | Affiche le tableau des modèles disponibles | `False` |
| `--stdout` | Affiche le JSON sur la sortie standard | `False` |
