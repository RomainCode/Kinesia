# LSF-prog : IA pour la langue des signes

Bienvenue sur la documentation de **LSF-prog**, une boîte à outils Python dédiée au traitement automatique de la langue des signes (LSF, LSFB et ASL).

Le projet est organisé en **modules Python indépendants** (un fichier `.py` par étape). Chaque couche communique directement en mémoire via des dictionnaires Python (`dict`) ou sur disque via des fichiers `.json`, **sans nécessiter la découpe intermédiaire de clips vidéo `.mp4`**.

---

## Architecture globale du pipeline

```mermaid
flowchart TD
    V["Vidéo brute (.mp4)"] --> E["extract.py<br/>Extraction géométrique MediaPipe Holistic<br/>• Corps 33 pts + mains 21 pts G/D (225 dims)<br/>• Trajectoires cinématiques 2D/3D"]
    
    E -->|"dict ou coords.json<br/>(+ cache .landmarks.pkl)"| S["segment.py<br/>Segmentation temporelle (SLBD)<br/>• Énergie Savitzky-Golay et courbure 2D<br/>• Vallées d'épenthèse et élagage<br/>• Sans découpe .mp4 obligatoire"]
    
    S -->|"dict ou segments.json"| P["predict.py<br/>Inférence et reconnaissance (SLR)<br/>• Découpage matriciel direct [start-pad : end+pad]<br/>• Modèles d'IA interchangeables"]
    E -.->|"features_225 (T, 225)"| P
    
    subgraph "Modèles d'IA interchangeables (predict.py)"
        M1["model='multistream'<br/>(12 flux : coordonnées, Héron, LDS)"]
        M2["model='transformer'<br/>(Spatial-Temporal Transformer Pro)"]
        M3["model='gru'<br/>(Bi-GRU résiduel + attention)"]
    end
    
    M1 & M2 & M3 -.-> P
    P -->|"dict ou predictions.json"| OUT["Résultats Top-K<br/>• Mots prédits et scores de confiance"]
    
    S -.-> T["tune.py<br/>Évaluation et calibration multi-vidéos<br/>• Optimisation continue (F1, IoU, comptage)"]
```

---

## Les modules du projet

| Étape | Fichier | Rôle | Entrée | Sortie |
| :---: | :--- | :--- | :--- | :--- |
| **1. Extraction** | [`extract.py`](segmentation/engine.md) | Extraction des coordonnées géométriques 3D (225 dims) et pistes cinématiques | Vidéo `.mp4` ou cache `.pkl` | `dict` / `coords.json` |
| **2. Segmentation** | [`segment.py`](segmentation/segment_api.md) | Détection des frontières temporelles des signes sans export `.mp4` requis | `dict`/`json` de `extract.py` ou `.mp4` | `dict` / `segments.json` |
| **3. Prédiction** | [`predict.py`](inference/pipeline.md) | Reconnaissance des signes avec modèles d'IA interchangeables | `dict`/`json` de `segment.py` + `extract.py` | `dict` / `predictions.json` |
| **4. Entraînement** | [`train.py`](recognition/training.md) | Entraînement unifié et augmentation 3D des modèles de reconnaissance | Dataset LSFB (`poses_raw/`) | `.keras` + `dict` / `report.json` |
| **5. Calibration** | [`tune.py`](segmentation/tuning.md) | Évaluation vectorisée et optimisation continue multi-vidéos | Annotations `.json` | `dict` / `best_params.json` |
| **6. Serveur web** | [`server/app.py`](api/server.md) | Serveur Flask temps réel (MediaPipe client, chat, avatar `/poses`, quotas UUID) | Flux géométrique HTTP JSON | Mots Top-K + fichiers `/poses` |

---

## Démarrage rapide

### 1. En Python (100 % en mémoire, sans fichier `.mp4` découpé)

```python
import extract
import segment
import predict

# 1. Extraction géométrique 3D (225 dimensions + pistes cinématiques)
coords = extract.extract_coordinates("bonjour-3.mp4")

# 2. Segmentation temporelle (sans créer de clips .mp4)
seg = segment.segment_video(coords)

# 3. Inférence avec modèles d'IA interchangeables ("multistream", "transformer", "gru")
preds = predict.predict_signs(seg, coords, model="multistream")

for item in preds["predictions"]:
    top1 = item["top_predictions"][0]
    print(f"Signe #{item['sign_id']} ({item['start_time']}s -> {item['end_time']}s) : {top1['sign']} ({top1['confidence_pct']}%)")
```

### 2. En ligne de commande (chaînage par fichiers JSON)

```bash
# Étape 1 : extraire les coordonnées géométriques en JSON
python extract.py bonjour-3.mp4 -o bonjour_coords.json

# Étape 2 : segmenter à partir du JSON de coordonnées
python segment.py bonjour_coords.json -o bonjour_segments.json

# Étape 3 : prédire les signes avec le modèle de votre choix
python predict.py bonjour_segments.json --coords bonjour_coords.json --model multistream -o predictions.json
```

---

## Plan de la documentation

- [**Guide de démarrage**](getting-started/installation.md) : installation des dépendances, modèles MediaPipe et prise en main rapide.
- [**Extraction (`extract.py`)**](segmentation/engine.md) : extraction 3D normalisée (225 dimensions) et cache `.landmarks.pkl`.
- [**Segmentation (`segment.py` et `tune.py`)**](segmentation/overview.md) : algorithme cinématique, calibration continue et analyse de l'IoU.
- [**Entraînement et modèles (`train.py`)**](recognition/training.md) : sélection des mots, augmentation 3D et architectures (Multi-Stream, Transformer Pro, Bi-GRU).
- [**Inférence (`predict.py`)**](inference/pipeline.md) : utilisation des modèles interchangeables et formats de sortie.
- [**Docu API**](api/server.md) : référence technique de [`server/app.py`](api/server.md), [`extract.py`](api/extract.md), [`segment.py`](api/segment.md), [`predict.py`](api/predict.md), [`train.py`](api/train.md) et [`tune.py`](api/tune.md).
