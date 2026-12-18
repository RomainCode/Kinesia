# Module `extract.py`

Le module [`extract.py`](file:///c:/Users/romai/Documents/LSF-prog/extract.py) réalise la **première étape** du pipeline. Il extrait en une seule passe vidéo les coordonnées géométriques 3D du corps et des mains via **MediaPipe Holistic**, les normalise par rapport au cou et retourne un dictionnaire Python (`dict`) ou exporte un fichier `.json`.

!!! tip "Version améliorée étudiée par l'équipe (`test_LSFB_detection_coup/`)"
    Pour découvrir les travaux d'amélioration sur la détection visuelle — ajout de **35 points du visage**, **16 *blendshapes*** (271 caractéristiques), normalisation par la distance 3D inter-épaules et quantification NPZ `int16` — consultez la page [**Extraction V2 (271D, visage & NPZ)**](extraction_v2.md).

---

## 1. Fonctionnement de l'extraction 3D

```mermaid
flowchart LR
    V["Vidéo (.mp4)"] --> MP["MediaPipe Holistic"]
    MP --> K["Pistes cinématiques"]
    MP --> F["Matrice (T × 225)"]
    K & F --> D["dict / JSON / .pkl"]
```

À chaque frame $t \in [0, T-1]$, [`extract_coordinates`](file:///c:/Users/romai/Documents/LSF-prog/extract.py#L94-L320) génère deux structures :

1. **Les pistes cinématiques (`kinematic_tracks`)** :
   - Position 3D des poignets (`wrist_R`, `wrist_L`), du barycentre du bout des 5 doigts (`fingers_R`, `fingers_L`), hauteur moyenne des épaules (`shoulders_y`) et détection des frames vides (`is_blank`).
   - Utilisées par [`segment.py`](segment_api.md) pour calculer l'énergie cinétique et découper les signes.

2. **La matrice géométrique normalisée (`features_225` de forme `(T, 225)`)** :
   - **Corps et visage (Pose)** : 33 points $\times 3 = 99$ dimensions.
   - **Main gauche** : 21 points $\times 3 = 63$ dimensions.
   - **Main droite** : 21 points $\times 3 = 63$ dimensions.
   - **Centrage sur le cou** : toutes les coordonnées sont centrées sur le milieu des épaules $\text{Cou} = \frac{P_{11} + P_{12}}{2}$ afin d'être invariantes à la position du signeur dans l'image.
   - Utilisée directement en mémoire par [`predict.py`](../inference/pipeline.md) sans ré-ouvrir la vidéo.

---

## 2. Utilisation en Python

```python
import extract

# Extraction (ou chargement rapide depuis le cache .landmarks.pkl)
coords = extract.extract_coordinates(
    video_path="bonjour-3.mp4",
    output_json="bonjour_coords.json",  # Optionnel
    use_cache=True
)

print("FPS :", coords["video_info"]["fps"])
print("Frames :", coords["video_info"]["total_frames"])
print("Dimensions features_225 :", coords["features_225"].shape)  # (324, 225)
```

La fonction [`load_coordinates`](file:///c:/Users/romai/Documents/LSF-prog/extract.py#L340-L398) permet également de charger indifféremment un `dict`, un fichier `.json`, un cache `.landmarks.pkl` ou une vidéo `.mp4` :

```python
coords = extract.load_coordinates("bonjour_coords.json")
```

---

## 3. Utilisation en ligne de commande

```bash
# Extraire les coordonnées et sauvegarder dans un fichier JSON
python extract.py bonjour-3.mp4 -o bonjour-3_coords.json

# Forcer la ré-extraction sans utiliser le cache .landmarks.pkl
python extract.py bonjour-3.mp4 --no_cache -o bonjour-3_coords.json

# Afficher le JSON sur la sortie standard (stdout)
python extract.py bonjour-3.mp4 --stdout -q
```
