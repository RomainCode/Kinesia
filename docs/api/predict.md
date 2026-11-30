# Référence API : `predict.py`

Module d'inférence et de reconnaissance de signes (SLR) à modèles d'IA interchangeables, fonctionnant directement sur les dictionnaires ou fichiers JSON de segmentation et de coordonnées.

---

## `predict_signs`

```python
def predict_signs(
    segmentation_source: Union[Dict[str, Any], str],
    coordinates_source: Optional[Union[Dict[str, Any], str]] = None,
    model: str = "multistream",
    classes_path: Optional[str] = None,
    padding_frames: int = 5,
    top_k: int = 3,
    output_json: Optional[str] = None,
    use_cache: bool = True,
    verbose: bool = True
) -> Dict[str, Any]
```

### Paramètres
- **`segmentation_source`** (`Union[Dict[str, Any], str]`) : dictionnaire retourné par `segment.segment_video(...)`, chemin vers un JSON de segmentation ou chemin vers une vidéo.
- **`coordinates_source`** (`Optional[Union[Dict[str, Any], str]]`, défaut : `None`) : dictionnaire retourné par `extract.extract_coordinates(...)` ou chemin vers le fichier JSON / `.pkl` de coordonnées.
- **`model`** (`str`, défaut : `"multistream"`) : clé du modèle dans `MODEL_REGISTRY` (`"multistream"`, `"multistream_paper"`, `"transformer"`, `"transformer_base"`, `"gru"`) ou chemin vers un fichier `.keras`.
- **`classes_path`** (`Optional[str]`, défaut : `None`) : fichier JSON des classes (résolu automatiquement si `None`).
- **`padding_frames`** (`int`, défaut : `5`) : nombre de frames de contexte ajoutées avant `start_frame` et après `end_frame` lors du découpage de `features_225`.
- **`top_k`** (`int`, défaut : `3`) : nombre de prédictions les plus probables retournées par signe.
- **`output_json`** (`Optional[str]`, défaut : `None`) : sauvegarde le dictionnaire de prédictions dans ce fichier JSON si renseigné.

### Valeur de retour
Retourne un `dict` contenant `video_info`, `model_info`, `summary` et `predictions`.

---

## `SignPredictor`

```python
class SignPredictor:
    def __init__(
        self,
        model: str = "multistream",
        classes_path: Optional[str] = None,
        max_frames: int = 100
    )
    def predict_sequences(
        self,
        sequences_225: List[np.ndarray],
        batch_size: int = 16
    ) -> np.ndarray
```

Adaptateur universel qui charge n'importe quel modèle Keras enregistré et convertit à la volée une liste de matrices `(T_i, 225)` vers le format requis par l'architecture.

---

## `list_available_models`

```python
def list_available_models() -> Dict[str, Dict[str, Any]]
```

Retourne le dictionnaire de tous les modèles enregistrés dans `MODEL_REGISTRY` avec leur chemin, leur description et leur disponibilité sur le disque.
