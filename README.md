# Kinesia — Traduction bidirectionnelle en Langue des Signes

**Kinesia** est une boîte à outils Python et une application web temps réel dédiées à la traduction bidirectionnelle entre la **Langue des Signes** (LSF / LSFB / ASL) et le **français**, développée à **IMT Atlantique**.

> **Documentation en ligne :** **[https://romaincode.github.io/Kinesia/](https://romaincode.github.io/Kinesia/)**
>
> **Accès rapide :**
> [Installation](https://romaincode.github.io/Kinesia/getting-started/installation/) · [Prise en main rapide](https://romaincode.github.io/Kinesia/getting-started/quickstart/) · [API Serveur Flask](https://romaincode.github.io/Kinesia/api/server/) · [API Inférence](https://romaincode.github.io/Kinesia/api/predict/)

---

## Présentation du projet

Kinesia couvre les deux sens de communication, directement depuis un navigateur équipé d'une simple webcam ou via des modules Python indépendants :

- **Signes → Texte & Voix :** extraction squelettique 3D (**MediaPipe Holistic**, 225 dimensions normalisées), segmentation temporelle automatique des gestes (SLBD) et reconnaissance par réseaux profonds interchangeables (**Multi-Stream 12 flux**, **Transformer Pro**, **Bi-GRU Attention**, vocabulaires de 50 à 500 signes).
- **Texte → Avatar 3D :** saisie d'un message dans la discussion pour enchaîner les animations de l'avatar **Three.js** à partir des modèles `.glb` centralisés dans `server/poses/`.
- **Architecture modulaire sans découpe vidéo :** chaque brique communique directement en mémoire (`dict`) ou par fichiers `.json`, sans générer de clips `.mp4` intermédiaires.

```mermaid
flowchart LR
    V["Vidéo / Webcam"] --> E["1. extract.py<br/>Squelette 3D (225D)"]
    E --> S["2. segment.py<br/>Segmentation SLBD"]
    S --> P["3. predict.py<br/>Modèles IA (50-500 mots)"]
    P --> OUT["Mots Top-K & Voix"]

    TU["tune.py<br/>Calibration"] -.-> S
    TR["train.py<br/>Entraînement"] -.-> P
    P <--> WEB["server/app.py<br/>Interface Web & Avatar 3D"]
```

---

## Premiers pas

### 1. Prérequis & installation

- **Python 3.10 à 3.14** (Windows, Linux ou macOS)
- Une webcam pour l'interface temps réel (optionnel pour l'utilisation hors ligne sur vidéos)

```bash
# Cloner le dépôt
git clone https://gitlab-df.imt-atlantique.fr/r25corta/traduction-lsf.git
cd traduction-lsf

# Créer et activer un environnement virtuel
python -m venv venv
# Windows :
venv\Scripts\activate
# Linux / macOS :
source venv/bin/activate

# Installer les dépendances
pip install tensorflow>=2.15.0 mediapipe>=0.10.14
pip install opencv-python numpy scipy pandas scikit-learn matplotlib flask
pip install mkdocs mkdocs-material
```

Vérifiez que les modèles `.keras` (placés dans `test_LSFB/`) sont bien détectés :

```bash
python predict.py --list_models
```

> Les modèles MediaPipe (`holistic_landmarker.task`) sont requis à la racine pour `extract.py`. Si nécessaire, consultez le [guide d'installation détaillé](https://romaincode.github.io/Kinesia/getting-started/installation/).

### 2. Lancer l'application web temps réel

```bash
python server/app.py
```

Ouvrez ensuite **[http://127.0.0.1:5000](http://127.0.0.1:5000)** dans votre navigateur :
- **Panneau gauche :** webcam avec MediaPipe Holistic côté client et avatar 3D Three.js.
- **Panneau droit :** discussion temps réel (mots reconnus + synthèse vocale) et saisie texte pour animer l'avatar.
- **Paramètres :** changement de modèle IA à la volée (50 à 500 mots), synthèse vocale, activation/désactivation de la détection de mouvement côté navigateur (ou flux continu vers le serveur).

### 3. Utiliser le pipeline en ligne de commande ou en Python

**En ligne de commande :**
```bash
# 1. Extraire les coordonnées 3D (225 dimensions)
python extract.py ma_video.mp4 -o coords.json

# 2. Segmenter les signes
python segment.py coords.json -o segments.json

# 3. Reconnaître les signes (multistream_500, multistream_50, transformer_500, gru_50, etc.)
python predict.py segments.json --coords coords.json --model multistream_500 -o predictions.json
```

**En Python (100 % en mémoire) :**
```python
import extract
import segment
import predict

coords = extract.extract_coordinates("ma_video.mp4")
seg = segment.segment_video(coords)
preds = predict.predict_signs(seg, coords, model="multistream_500", top_k=3)

for item in preds["predictions"]:
    top1 = item["top_predictions"][0]
    print(f"#{item['sign_id']} [{item['start_time']}s -> {item['end_time']}s] : {top1['sign']} ({top1['confidence_pct']}%)")
```

---

## Documentation complète

Toute la documentation technique (théorie, architectures, benchmarks, formats de données et références API) est publiée en ligne sur **[https://romaincode.github.io/Kinesia/](https://romaincode.github.io/Kinesia/)**.

### Consulter la documentation

- **En ligne (recommandé) :** **[https://romaincode.github.io/Kinesia/](https://romaincode.github.io/Kinesia/)**
- **En local via MkDocs :**
  ```bash
  python -m mkdocs serve
  ```
  Puis ouvrez **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.
- **Directement hors ligne :** ouvrez le site généré [`site/index.html`](site/index.html) dans votre navigateur.

### Sommaire rapide

| Section | Liens (en ligne) |
| :--- | :--- |
| **Démarrage** | [Installation et prérequis](https://romaincode.github.io/Kinesia/getting-started/installation/) · [Prise en main rapide](https://romaincode.github.io/Kinesia/getting-started/quickstart/) |
| **Pipeline & Algorithmes** | [Extraction (`extract.py`)](https://romaincode.github.io/Kinesia/segmentation/engine/) · [Extraction V2 (271D & NPZ)](https://romaincode.github.io/Kinesia/segmentation/extraction_v2/) · [Segmentation SLBD](https://romaincode.github.io/Kinesia/segmentation/overview/) · [Calibration (`tune.py`)](https://romaincode.github.io/Kinesia/segmentation/tuning/) |
| **Modèles & Entraînement** | [Vue d'ensemble des modèles](https://romaincode.github.io/Kinesia/recognition/models_overview/) · [Entraînement (`train.py`)](https://romaincode.github.io/Kinesia/recognition/training/) · [Approche V2 (`detection_coup`)](https://romaincode.github.io/Kinesia/recognition/detection_coup_v2/) · [Inférence (`predict.py`)](https://romaincode.github.io/Kinesia/inference/pipeline/) · [Reformulation LLM (étude)](https://romaincode.github.io/Kinesia/inference/llm_reformulation/) |
| **Références API** | [`server/app.py`](https://romaincode.github.io/Kinesia/api/server/) · [`extract.py`](https://romaincode.github.io/Kinesia/api/extract/) · [`segment.py`](https://romaincode.github.io/Kinesia/api/segment/) · [`predict.py`](https://romaincode.github.io/Kinesia/api/predict/) · [`train.py`](https://romaincode.github.io/Kinesia/api/train/) · [`tune.py`](https://romaincode.github.io/Kinesia/api/tune/) |
| **Outils** | [Scripts utilitaires (`replay_media.py`)](https://romaincode.github.io/Kinesia/tools/converters/) · [Visualiseurs web](https://romaincode.github.io/Kinesia/tools/web_visualizers/) |

---

## Structure du dépôt

```text
traduction-lsf/
├── extract.py                 # Extraction squelettique 3D MediaPipe Holistic (225D)
├── segment.py                 # Segmentation temporelle des signes (SLBD)
├── predict.py                 # Inférence batch / temps réel multi-modèles
├── train.py                   # Entraînement et augmentation 3D (Multi-Stream, Transformer, Bi-GRU)
├── tune.py                    # Évaluation et calibration multi-vidéos de la segmentation
├── replay_media.py            # Relecture OpenCV 2D des landmarks JSON
├── server/
│   ├── app.py                 # Serveur Flask & API REST temps réel
│   ├── poses/                 # Modèles et animations 3D (.glb) centralisés
│   └── static/                # Interface web (HTML/CSS/JS, MediaPipe Web, Three.js)
├── test_LSFB/                 # Modèles Keras entraînés (.keras) et vocabulaires (_classes.json)
├── test_LSFB_detection_coup/  # Chaîne V2 étudiée par l'équipe (271D visage+blendshapes, NPZ, split par signeur, webcam causale)
├── docs/                      # Sources Markdown de la documentation MkDocs
├── site/                      # Site de documentation statique généré
└── mkdocs.yml                 # Configuration MkDocs Material
```

---

## Auteurs et licence

Projet développé à **IMT Atlantique** par :
**Pierre Bernard, Swann Bigot, Camille Dussech, Marie Caillaud, Romain Cortale, Abdessamad Houaf, Quentin Le Prince.**

Distribué sous licence **GNU General Public License v3.0 (GPL-3.0)** — voir [`LICENCE.txt`](LICENCE.txt).
