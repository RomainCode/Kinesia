# Référence API : `segment.py`

Module de détection des frontières temporelles des signes (SLBD) à partir d'un dictionnaire/JSON de coordonnées ou d'une vidéo.

---

## `segment_video`

```python
def segment_video(
    source: Union[Dict[str, Any], str],
    output_json: Optional[str] = None,
    params: Optional[Union[Dict[str, Any], str]] = None,
    use_cache: bool = True,
    fps_override: Optional[float] = None,
    export_clips: bool = False,
    clips_dir: str = "detected_signs",
    padding_frames: int = 5,
    model_path: str = "holistic_landmarker.task",
    verbose: bool = True
) -> Dict[str, Any]
```

### Paramètres
- **`source`** (`Union[Dict[str, Any], str]`) : dictionnaire retourné par `extract.extract_coordinates(...)`, chemin vers un fichier JSON de coordonnées ou chemin vers une vidéo (`.mp4`).
- **`output_json`** (`Optional[str]`, défaut : `None`) : chemin du fichier JSON de sortie.
- **`params`** (`Optional[Union[dict, str]]`, défaut : `None`) : hyperparamètres personnalisés ou chemin vers un fichier JSON.
- **`use_cache`** (`bool`, défaut : `True`) : réutilise le cache `.landmarks.pkl` si `source` est une vidéo.
- **`fps_override`** (`Optional[float]`, défaut : `None`) : force la fréquence d'images (FPS).
- **`export_clips`** (`bool`, défaut : `False`) : découpe également chaque signe en clip `.mp4` si activé.
- **`clips_dir`** (`str`, défaut : `"detected_signs"`) : dossier cible si `export_clips=True`.
- **`padding_frames`** (`int`, défaut : `5`) : marge de frames ajoutée aux clips si `export_clips=True`.
- **`verbose`** (`bool`, défaut : `True`) : affiche le bilan dans le terminal.

### Valeur de retour
Retourne un `dict` contenant `video_info`, `summary`, `parameters`, `signs` et `resting_intervals`.

---

## `compute_kinematics`

```python
def compute_kinematics(coords_data: Dict[str, Any]) -> Dict[str, Any]
```

Calcule les vitesses 2D des poignets et des doigts, l'énergie cinétique lissée par filtre de Savitzky-Golay (`E_smooth`) et la courbure directionnelle (`curvature`).

---

## `detect_sign_boundaries`

```python
def detect_sign_boundaries(
    kinematics: Dict[str, Any],
    min_sign_sec: float = 0.3032,
    prominence: float = 0.0616,
    velocity_thresh: float = 0.4784,
    signing_space_margin: float = 0.176,
    gap_max_sec: float = 0.2941,
    valley_rel_depth: float = 0.496,
    enable_sub_split: bool = True,
    min_peak_thresh: float = 0.2372,
    min_split_ratio: float = 1.6121,
    epenthesis_trim_ratio: float = 0.2542,
    curvature_weight: float = 0.3956,
    min_active_vel: float = 0.0
) -> Dict[str, Any]
```

Segmente le profil cinématique en signes élémentaires et intervalles de repos.

Le paramètre optionnel `min_active_vel` (défaut : `0.0` hors ligne) permet en flux webcam temps réel (ex. `min_active_vel=0.18` dans `server/app.py`) d'exiger une vitesse minimale des mains dans l'espace gestuel afin que des mains immobiles devant la caméra n'ouvrent pas de segment actif.
