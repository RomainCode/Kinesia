# Installation et prérequis

Ce guide détaille l'environnement requis, l'installation des dépendances Python et les fichiers nécessaires au fonctionnement de **LSF-prog**.

---

## 1. Prérequis système

- **Système d'exploitation** : Windows 10/11, Linux (Ubuntu 20.04+) ou macOS.
- **Python** : Python 3.10 à 3.14.
- **GPU (optionnel)** : carte graphique NVIDIA avec CUDA recommandée pour l'entraînement (`train.py`). L'extraction, la segmentation et l'inférence tournent rapidement sur CPU.

---

## 2. Installation des dépendances Python

Créez un environnement virtuel puis installez les paquets requis :

```bash
python -m venv venv
# Sous Windows :
venv\Scripts\activate
# Sous Linux / macOS :
source venv/bin/activate

pip install tensorflow>=2.15.0 mediapipe>=0.10.14
pip install opencv-python numpy scipy pandas scikit-learn matplotlib flask
pip install mkdocs mkdocs-material
```

| Paquet | Rôle |
| :--- | :--- |
| `mediapipe` | Détection et suivi squelettique 3D (Holistic Landmarker) dans [`extract.py`](../segmentation/engine.md) |
| `tensorflow` | Exécution et entraînement des modèles Keras dans [`predict.py`](../inference/pipeline.md) et [`train.py`](../recognition/training.md) |
| `opencv-python` | Lecture des flux vidéo |
| `scipy` | Filtre de Savitzky-Golay, détection de vallées (`find_peaks`) et optimisation continue dans [`segment.py`](../segmentation/segment_api.md) et [`tune.py`](../segmentation/tuning.md) |
| `numpy` | Calculs matriciels vectorisés |
| `flask` | Serveur web et API REST temps réel dans [`server/app.py`](../api/server.md) |

---

## 3. Structure des fichiers à la racine

Assurez-vous que le fichier `holistic_landmarker.task` est présent à la racine du projet :

```text
LSF-prog/
├── holistic_landmarker.task   # Modèle MediaPipe Holistic
├── extract.py                 # Extraction géométrique 3D
├── segment.py                 # Segmentation temporelle
├── predict.py                 # Inférence à modèles interchangeables
├── train.py                   # Entraînement des modèles
├── tune.py                    # Calibration et évaluation
├── server/                    # Serveur Flask temps réel et interface web
└── test_LSFB/                 # Modèles .keras entraînés et dataset LSFB
```

> [!TIP]
> Si `holistic_landmarker.task` est absent, téléchargez-le depuis le dépôt officiel MediaPipe :
> [Télécharger holistic_landmarker.task](https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task)

---

## 4. Vérification de l'installation

Vérifiez que les modèles d'IA enregistrés sont bien détectés :

```bash
python predict.py --list_models
```
