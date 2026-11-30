# Convertisseurs et scripts utilitaires

Ce répertoire regroupe les outils complémentaires de conversion d'annotations externes et de visualisation vidéo.

---

## 1. Convertisseur XML SignStream (`convert_boston_xml.py`)

Les corpus de l'université de Boston (ASLLRP) fournissent leurs annotations au format **SignStream XML** (`boston-la.xml`, `siblings.xml`).

Le script [`convert_boston_xml.py`](file:///c:/Users/romai/Documents/LSF-prog/convert_boston_xml.py) lit ces fichiers XML et génère un fichier JSON de vérité terrain directement compatible avec [`tune.py`](../segmentation/tuning.md) :

```bash
python convert_boston_xml.py boston-la.xml boston-la.mp4 boston-la_ground_truth.json
```

---

## 2. Extracteur géométrique unifié (`extract.py`)

Toutes les opérations d'extraction et de normalisation des coordonnées squelettiques sont réunies dans [`extract.py`](../segmentation/engine.md) :
- Détection MediaPipe Holistic (33 points pour le corps et 42 points pour les deux mains).
- Normalisation géométrique 3D centrée sur le cou.
- Gestion automatique du cache binaire `.landmarks.pkl` et de l'export `.json`.

---

## 3. Lecteur vidéo et squelette OpenCV (`replay_media.py`)

Le script [`replay_media.py`](file:///c:/Users/romai/Documents/LSF-prog/replay_media.py) permet de relire un fichier JSON de coordonnées superposé à la vidéo correspondante dans une fenêtre OpenCV.
