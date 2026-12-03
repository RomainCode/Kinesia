# Traduction LSF

Pipeline de vision par ordinateur en temps réel pour l'extraction, la visualisation, la normalisation spatiale et l'enregistrement de squelettes 3D (haut du corps, mains, repères faciaux et expressions) dédiés à la reconnaissance de la **Langue des Signes Française (LSF)**.

---

## Fonctionnalités

* **Détection holistique asynchrone (`SkeletonDetector`) :** Utilise `MediaPipe HolisticLandmarker` en mode `LIVE_STREAM` (non bloquant) cadencé à **25 FPS** pour extraire simultanément la posture, les mains et le visage.
* **Sélection de repères pertinents pour la LSF :** Conserve le haut du corps, les 21 articulations par main, les contours expressifs du visage (yeux, sourcils, nez, bouche) ainsi que **16 *blendshapes*** (expressions faciales essentielles à la grammaire de la LSF).
* **Normalisation spatiale (`SkeletonNormalizer`) :** Rend les coordonnées invariantes à la position du signeur dans le cadre et à sa distance par rapport à la caméra :
  * **Translation :** Centrage de tous les points 3D autour du cou (`neck`, origine $(0, 0, 0)$).
  * **Mise à l'échelle :** Division par la distance inter-épaules ($\Vert{}\vec{P}_{\text{épaule\_G}} - \vec{P}_{\text{épaule\_D}}\Vert{}_2$).
  * **Gestion des occultations :** Les parties non détectées restent à `[0.0, 0.0, 0.0]` sans fausser la normalisation, et les *blendshapes* (déjà invariants d'échelle) sont conservés tels quels.
* **Outils de constitution de dataset & visualisation :**
  * Affichage en temps réel du squelette 2D superposé à l'image (corps en bleu/vert, main gauche en orange, main droite en magenta, visage en jaune).
  * Extraction automatisée depuis des vidéos existantes (`.mp4`, `.avi`, etc.) avec rééchantillonnage temporel à **25 FPS**.
  * Capture interactive via webcam avec déclenchement manuel de l'enregistrement et export structuré au format **JSON**.
* **Vectorisation prête pour le Machine Learning :** Convertit chaque image traitée en un vecteur 1D `float32` de **271 caractéristiques**.

---

## Architecture du projet

```text
traduction-lsf/
├── models/
│   └── holistic_landmarker.task   # Modèle pré-entraîné Google MediaPipe
├── skeleton_detector.py           # Détection MediaPipe et vectorisation (271D)
├── skeleton_normalizer.py         # Centrage sur le cou et mise à l'échelle inter-épaules
├── extract_video.py               # Extraction de landmarks depuis une vidéo locale (.mp4)
├── record_webcam.py               # Enregistrement interactif d'un dataset via webcam
└── README.md
```

---

## Structure du vecteur de caractéristiques (271 dimensions)

La méthode `frame_to_vector()` concatène les données normalisées dans l'ordre suivant :

| Composante | Détail des points extraits | Coordonnées / Valeurs | Dimensions |
| :--- | :--- | :---: | :---: |
| **Haut du corps (`body`)** | Cou (calculé), épaules, coudes, poignets, hanches (9 points) | $9 \times (x, y, z)$ | **27** |
| **Main gauche (`left_hand`)** | 21 articulations de la main | $21 \times (x, y, z)$ | **63** |
| **Main droite (`right_hand`)** | 21 articulations de la main | $21 \times (x, y, z)$ | **63** |
| **Visage (`face`)** | Nez (5), yeux (8), sourcils (10), bouche (11) — 34 points | $34 \times (x, y, z)$ | **102** |
| **Expressions (`blendshapes`)** | Haussement/froncement sourcils, clignements, sourires, ouverture mâchoire, etc. | 16 scores $[0, 1]$ | **16** |
| **Total** | | | **271** |

---

## Installation

### 1. Prérequis
* Python 3.9 ou supérieur
* Une webcam fonctionnelle (pour la capture en direct)

### 2. Cloner le dépôt et installer les dépendances
```bash
git clone [https://gitlab-df.imt-atlantique.fr/r25corta/traduction-lsf.git](https://gitlab-df.imt-atlantique.fr/r25corta/traduction-lsf.git)
cd traduction-lsf
pip install opencv-python numpy mediapipe
```

### 3. Ajouter le modèle MediaPipe
Téléchargez le modèle pré-entraîné **`holistic_landmarker.task`** depuis la documentation officielle Google MediaPipe et placez-le dans le dossier `models/` à la racine du projet (`models/holistic_landmarker.task`).

---

## Utilisation

### 1. Extraire les repères depuis une vidéo existante
Placez votre vidéo source à la racine du projet (par défaut `bapteme.mp4` dans `VIDEO_PATH`), puis lancez le script :

```bash
python extract_video.py
```

* Le script échantillonne la vidéo à **25 FPS** en se basant sur l'horodatage réel (`CAP_PROP_POS_MSEC`), affiche le squelette détecté en direct et génère automatiquement le fichier `<nom_video>_landmarks.json` (ex. `bapteme_landmarks.json`).
* Appuyez sur **`q`** à tout moment pour interrompre l'analyse et sauvegarder les frames déjà traitées.

### 2. Enregistrer un dataset via la webcam
Lancez l'interface de capture interactive :

```bash
python record_webcam.py
```

* **Mode ATTENTE :** La webcam s'ouvre avec la superposition du squelette pour vous permettre de vérifier votre cadrage.
* **Appuyer sur `a` :** Démarre l'enregistrement des repères normalisés à **25 FPS** (`[REC] Enregistrement en cours...`).
* **Appuyer sur `q` :** Arrête la capture et sauvegarde la séquence dans `sign_language_record.json`.

### 3. Tester la détection brute et la vectorisation
Pour vérifier uniquement l'acquisition MediaPipe et la taille du vecteur généré :

```bash
python skeleton_detector.py
```

### 4. Utilisation dans un script Python
```python
import cv2
from skeleton_detector import SkeletonDetector
from skeleton_normalizer import SkeletonNormalizer

detector = SkeletonDetector()
normalizer = SkeletonNormalizer()

cap = cv2.VideoCapture(0)
ret, frame = cap.read()

if ret:
    # 1. Extraction des points clés bruts
    raw_data = detector.process_frame(frame)
    
    # 2. Normalisation (centrage sur le cou + mise à l'échelle par les épaules)
    norm_data = normalizer.normalize_frame(raw_data)
    
    # 3. Conversion en vecteur 1D de taille (271,)
    feature_vector = detector.frame_to_vector(norm_data)
    print("Shape du vecteur :", feature_vector.shape)

cap.release()
```

---

## Format des données JSON exportées

Les scripts `extract_video.py` et `record_webcam.py` produisent une liste chronologique d'objets JSON structurés comme suit :

```json
[
    {
        "frame_index": 0,
        "timestamp_ms": 40,
        "landmarks": {
            "body": {
                "neck": [0.0, 0.0, 0.0],
                "left_shoulder": [0.5, 0.02, -0.04],
                "right_shoulder": [-0.5, -0.02, 0.04]
            },
            "left_hand": [[...]],
            "right_hand": [[...]],
            "face": {
                "nose": [[...]],
                "left_eye": [[...]],
                "right_eye": [[...]],
                "left_eyebrow": [[...]],
                "right_eyebrow": [[...]],
                "mouth": [[...]],
                "blendshapes": {
                    "browInnerUp": 0.12,
                    "jawOpen": 0.04
                }
            },
            "normalization": {
                "origin": "neck",
                "scale": 0.284
            }
        }
    }
]
```

---

## Feuille de route

- [x] Extraction temps réel des repères corps, mains, visage et *blendshapes*
- [x] Normalisation spatiale invariante à la position et à la distance
- [x] Vectorisation 1D (`271` features)
- [x] Outils de visualisation et d'export JSON (depuis fichiers vidéo et webcam en direct)
- [ ] Constitution et annotation d'un jeu de données multi-signes en LSF
- [ ] Entraînement d'un modèle séquentiel (LSTM / Transformer) pour la classification des signes
- [ ] Intégration de l'inférence et affichage de la traduction en direct

---

## Auteurs et contexte

Projet développé dans le cadre d'un projet académique à **IMT Atlantique**.