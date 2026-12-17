# Scripts utilitaires

Cette section regroupe les outils complémentaires d'extraction de coordonnées et de visualisation vidéo.

---

## 1. Extracteur géométrique unifié (`extract.py`)

Toutes les opérations d'extraction et de normalisation des coordonnées squelettiques sont réunies dans [`extract.py`](../segmentation/engine.md) :
- Détection MediaPipe Holistic (33 points pour le corps et 42 points pour les deux mains).
- Normalisation géométrique 3D centrée sur le cou.
- Gestion automatique du cache binaire `.landmarks.pkl` et de l'export `.json`.

---

## 2. Lecteur de landmarks OpenCV (`replay_media.py`)

Le script `replay_media.py` permet de relire les landmarks 2D/3D des mains dans une fenêtre OpenCV avec cadrage automatique (`calculate_auto_framing`). Il prend en charge les trois formats JSON utilisés dans le projet :
- dictionnaire `{"frames": [{"timestamp_ms", "left_hand", "right_hand"}]}` ;
- liste de frames `[{"timestamp_ms", "landmarks": {"left_hand", "right_hand"}}]` (ex. `sign_video_landmarks.json`) ;
- sortie JSON d'`extract.py` (`video_info` + `features_225`).

```bash
python replay_media.py                       # sélectionne le JSON de landmarks valide le plus récent
python replay_media.py sign_video_landmarks.json
```
