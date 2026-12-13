# Scripts utilitaires

Cette section regroupe les outils complémentaires d'extraction de coordonnées et de visualisation vidéo.

---

## 1. Extracteur géométrique unifié (`extract.py`)

Toutes les opérations d'extraction et de normalisation des coordonnées squelettiques sont réunies dans [`extract.py`](../segmentation/engine.md) :
- Détection MediaPipe Holistic (33 points pour le corps et 42 points pour les deux mains).
- Normalisation géométrique 3D centrée sur le cou.
- Gestion automatique du cache binaire `.landmarks.pkl` et de l'export `.json`.

---

## 2. Lecteur vidéo et squelette OpenCV (`replay_media.py`)

Le script [`replay_media.py`](file:///c:/Users/romai/Documents/LSF-prog/replay_media.py) permet de relire un fichier JSON de coordonnées superposé à la vidéo correspondante dans une fenêtre OpenCV.
