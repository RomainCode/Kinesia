# Référence API : `extract.py`

Module d'extraction des coordonnées géométriques 3D (MediaPipe Holistic) et de gestion du cache `.landmarks.pkl`.

---

## `extract_coordinates`

```python
def extract_coordinates(
    video_path: str,
    output_json: Optional[str] = None,
    use_cache: bool = True,
    fps_override: Optional[float] = None,
    model_path: str = "holistic_landmarker.task",
    include_full_skeleton: bool = True,
    verbose: bool = True
) -> Dict[str, Any]
```

### Paramètres
- **`video_path`** (`str`) : chemin vers le fichier vidéo (`.mp4`, `.avi`, `.mov`).
- **`output_json`** (`Optional[str]`, défaut : `None`) : exporte le dictionnaire au format `.json` si renseigné.
- **`use_cache`** (`bool`, défaut : `True`) : utilise le fichier cache `<video_path>.landmarks.pkl`.
- **`fps_override`** (`Optional[float]`, défaut : `None`) : force la fréquence d'images (FPS).
- **`model_path`** (`str`, défaut : `"holistic_landmarker.task"`) : chemin vers le modèle MediaPipe Holistic.
- **`include_full_skeleton`** (`bool`, défaut : `True`) : inclut la matrice `features_225` de forme `(T, 225)`.
- **`verbose`** (`bool`, défaut : `True`) : affiche la progression dans le terminal.

### Valeur de retour
Retourne un `dict` contenant :
- **`video_info`** (`dict`) : métadonnées de la vidéo (`file_name`, `file_path`, `fps`, `total_frames`, `duration_sec`, `resolution`).
- **`kinematic_tracks`** (`dict`) : trajectoires des poignets (`wrist_R`, `wrist_L`), du bout des doigts (`fingers_R`, `fingers_L`), hauteur des épaules (`shoulders_y`) et masque de frames vides (`is_blank`).
- **`features_225`** (`np.ndarray`) : matrice `(T, 225)` des coordonnées 3D centrées sur le cou.

---

## `load_coordinates`

```python
def load_coordinates(
    source: Union[Dict[str, Any], str],
    require_full_skeleton: bool = False,
    use_cache: bool = True,
    fps_override: Optional[float] = None,
    model_path: str = "holistic_landmarker.task",
    verbose: bool = False
) -> Dict[str, Any]
```

Chargeur universel acceptant indifféremment un `dict` déjà en mémoire, un fichier `.json`, un cache `.landmarks.pkl` ou une vidéo `.mp4`.
