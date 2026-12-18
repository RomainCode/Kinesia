# Extraction V2 : reconnaissance visuelle, normalisation et NPZ (`test_LSFB_detection_coup/`)

!!! info "Travaux d'amélioration de l'équipe (`test_LSFB_detection_coup/`)"
    En complément du module principal [`extract.py`](engine.md) (225 dimensions corps + mains utilisées par le serveur web), l'équipe a développé et étudié une **version améliorée de l'extraction et de la détection** dans le dossier `test_LSFB_detection_coup/`. Cette approche enrichit la représentation visuelle avec **35 points du visage**, **16 expressions faciales (*blendshapes*)**, une **normalisation d'échelle inter-épaules** et un stockage compact quantifié en **NPZ `int16`**.

---

## 1. Rôle dans la chaîne de traduction

Cette étape intervient au **début de la chaîne de traduction**. Son rôle est de transformer les images d'une vidéo en **données numériques exploitables** par le modèle de reconnaissance des signes : il s'agit de représenter les mouvements du signeur ainsi que ses expressions faciales sans transmettre directement les images brutes au modèle de classification.

```mermaid
flowchart LR
    V["Vidéos LSFB<br/>(dataset_LSFB/videos/)"] --> CV["OpenCV<br/>(FPS d'origine)"]
    CV --> MP["MediaPipe Holistic<br/>(détecteur neuf / vidéo)"]
    MP --> SEL["Sélection<br/>85 pts + 16 blendshapes"]
    SEL --> NORM["Normalisation<br/>(cou + échelle épaules)"]
    NORM --> Q["Quantification int16<br/>(× 10 000)"]
    Q --> NPZ["Fichier NPZ compressé<br/>(271 caractéristiques / frame)"]
```

---

## 2. Extraction MediaPipe et sélection des 271 caractéristiques

Le modèle retenu pour cette étape est **MediaPipe Holistic Landmarker**, qui permet de détecter à partir d'une même image les points associés au **corps**, aux **deux mains** et au **visage**.

- Les vidéos sont lues à l'aide de la bibliothèque **OpenCV**, puis traitées **image par image à leur fréquence d'origine**.
- Un **nouveau détecteur est créé pour chaque vidéo** afin de ne pas conserver le suivi d'un signeur d'un clip à l'autre.

Afin de limiter la quantité de données à traiter tout en conservant les indices non manuels essentiels à la langue des signes, une sélection de **85 points** et **16 scores d'expressions faciales (*blendshapes*)** a été effectuée :

| Composante | Indices dans `landmarks_q` | Nombre de points / scores | Dimensions | Détail |
| :--- | :---: | :---: | :---: | :--- |
| **Corps** | `0 – 7` | 8 points $\times 3$ | 24 | Épaules, coudes, poignets et hanches |
| **Main gauche** | `8 – 28` | 21 points $\times 3$ | 63 | 21 articulations MediaPipe |
| **Main droite** | `29 – 49` | 21 points $\times 3$ | 63 | 21 articulations MediaPipe |
| **Visage** | `50 – 84` | 35 points $\times 3$ | 105 | Nez, yeux, sourcils, bouche et contour du visage |
| **Expressions faciales** | `blendshapes_q` | 16 scores | 16 | Scores *blendshapes* (sourcils, clignements, bouche, mâchoire, etc.) |
| **Total par frame** | — | **85 pts + 16 scores** | **271** | **255 coordonnées + 16 scores** |

---

## 3. Normalisation spatiale et traitement de la profondeur $Z$

Une fois les coordonnées extraites, une étape de **normalisation** est réalisée afin de réduire l'influence de la position du signeur dans l'image et de sa taille apparente :

- **Coordonnées $X$ et $Y$ :** le **milieu des épaules** (le cou) est choisi comme origine de référence. Les coordonnées $X$ et $Y$ sont recentrées par rapport à ce point, puis **divisées par la distance tridimensionnelle entre les deux épaules**.
- **Profondeur $Z$ (traitement différencié) :**
  - **Corps :** la profondeur $Z$ est recentrée sur le milieu des épaules (sans division).
  - **Mains :** la profondeur relative au poignet est translatée à l'aide du $Z$ du poignet obtenu à partir du corps, puis recentrée sur le cou.
  - **Visage :** le $Z$ du visage est conservé tel quel, son origine étant différente.

!!! note "Hétérogénéité du repère de profondeur"
    En raison de ce traitement spécifique par partie anatomique (notamment le $Z$ brut du visage), **les profondeurs ne constituent pas un repère 3D homogène**. C'est pourquoi les descripteurs géométriques inter-segments de l'architecture multi-flux (`SkeletalStream`) travaillent dans le plan $(X, Y)$.

---

## 4. Quantification `int16` et format de stockage NPZ

Afin de réduire la taille des fichiers générés, une **quantification** est appliquée aux données :

1. Les valeurs sont **multipliées par $10\,000$**, arrondies, puis stockées sous forme d'**entiers signés sur 16 bits (`int16`)**.
2. Les points absents, ainsi que les valeurs non finies ou hors de la plage de représentation `int16`, sont **remplacés par zéro**.
3. Lors du chargement pour l'entraînement ou l'inférence, les valeurs sont reconverties en nombres flottants (`float32`) et **divisées par $10\,000$**.

Les données sont enregistrées dans un **fichier NPZ compressé** par vidéo contenant deux tableaux dépendant du nombre $N$ d'images de la vidéo :

| Clé NPZ | Dimensions | Type | Contenu |
| :--- | :---: | :---: | :--- |
| `landmarks_q` | `(N, 85, 3)` | `int16` | Coordonnées $X$, $Y$ et $Z$ des 85 points sélectionnés |
| `blendshapes_q` | `(N, 16)` | `int16` | 16 scores d'expressions faciales |

Le modèle de classification dispose ainsi de **271 caractéristiques par image** ($85 \times 3 = 255$ coordonnées + $16$ scores).

---

## 5. Implémentation et utilisation (`extract_dataset.py`)

Cette méthode est implémentée dans `test_LSFB_detection_coup/extract_dataset.py`, qui regroupe l'extraction et la normalisation initialement réalisées dans deux modules distincts.

### Prérequis de placement des fichiers
- Vidéos source dans `test_LSFB_detection_coup/dataset_LSFB/videos/`
- Modèle MediaPipe au chemin `test_LSFB_detection_coup/models/holistic_landmarker.task`

### Commandes d'exécution

```bash
cd test_LSFB_detection_coup

# Extraction complète du dataset
python extract_dataset.py

# Test rapide sur une vidéo par signe
python extract_dataset.py --limit-per-word 1

# Ré-extraction forcée (écrase les NPZ existants)
python extract_dataset.py --force
```

Les fichiers générés sont enregistrés dans `dataset_LSFB/captures_npz/`. L'extraction du dataset est effectuée **hors temps réel**, sans imposer une fréquence fixe de 25 FPS : la fréquence et les horodatages ne sont pas conservés dans les fichiers NPZ, ce format étant dédié à l'entraînement et à l'évaluation des modèles de reconnaissance de signes isolés.

---

## 6. Comparatif : Extraction V1 (`extract.py`) vs Extraction V2 (`extract_dataset.py`)

| Critère | V1 — `extract.py` (pipeline web) | V2 — `extract_dataset.py` (`test_LSFB_detection_coup/`) |
| :--- | :--- | :--- |
| **Points extraits** | 33 corps + 42 mains (75 pts) | **8 corps + 42 mains + 35 visage (85 pts)** |
| **Expressions faciales** | Non incluses | **16 *blendshapes* inclus** |
| **Vecteur par frame** | 225 dimensions | **271 dimensions** (255 + 16) |
| **Normalisation $X, Y$** | Centrage sur le cou | **Centrage sur le cou + division par distance 3D inter-épaules** |
| **Format de stockage** | `dict` / JSON / `.landmarks.pkl` (`float32`) | **NPZ compressé quantifié `int16` ($\times 10\,000$)** |
| **Usage principal** | Pipeline complet vidéo & serveur temps réel | **Chaîne d'amélioration détection & évaluation isolée** ([voir la suite](../recognition/detection_coup_v2.md)) |
