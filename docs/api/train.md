# Référence API : `train.py`

Module d'entraînement unifié des modèles de reconnaissance de signes (SLR) à architectures interchangeables (`multistream`, `multistream_paper`, `transformer`, `gru`).

---

## `train_model`

```python
def train_model(
    architecture: str = "multistream",
    dataset_dir: str = "dataset",
    top_n_classes: int = 10,
    selected_words: Optional[Union[List[str], str]] = None,
    resume_from: Optional[str] = None,
    max_samples_per_class: Optional[int] = 100,
    augment_factor: int = 2,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: Optional[float] = None,
    max_frames: int = 100,
    num_blocks: int = 3,
    noise_std: float = 0.008,
    rot_deg: float = 5.0,
    time_warp: float = 0.10,
    save_model_path: Optional[str] = None,
    output_json: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]
```

### Paramètres
- **`architecture`** (`str`, défaut : `"multistream"`) : architecture neuronale à entraîner (`"multistream"`, `"multistream_paper"`, `"transformer"`, `"gru"`).
- **`dataset_dir`** (`str`, défaut : `"dataset"`) : chemin vers le dossier du corpus LSFB contenant `instances.csv` et `poses_raw/`.
- **`top_n_classes`** (`int`, défaut : `10`) : nombre de signes les plus fréquents à sélectionner si `selected_words` est `None`.
- **`selected_words`** (`Optional[Union[List[str], str]]`, défaut : `None`) : liste sélective de mots à entraîner (ex. `["OUI", "NON", "MERCI"]`) ou chemin vers un fichier `.csv` / `.json` / `.txt`.
- **`resume_from`** (`Optional[str]`, défaut : `None`) : chemin vers un modèle `.keras` pré-entraîné pour reprendre l'entraînement (reprise exacte si le nombre de classes est identique, ou transfert des couches extractrices sinon). Recharge automatiquement le fichier `_classes.json` associé si `selected_words` n'est pas fourni.
- **`max_samples_per_class`** (`Optional[int]`, défaut : `100`) : nombre maximal de vidéos par classe (`None` ou `0` pour tout utiliser).
- **`augment_factor`** (`int`, défaut : `2`) : facteur multiplicatif d'augmentation 3D sur le jeu d'entraînement (`1` = pas d'augmentation, `2` = 1 original + 1 variation synthétique). Combiné automatiquement à une pondération `sample_weight` en racine carrée ($\sqrt{N_{\max}/N_c}$) pour rééquilibrer les classes rares.
- **`epochs`** (`int`, défaut : `30`) : nombre d'époques d'entraînement.
- **`batch_size`** (`int`, défaut : `32`) : taille de lot (batch).
- **`learning_rate`** (`Optional[float]`, défaut : `None`) : taux d'apprentissage initial (automatique selon l'architecture si `None`).
- **`max_frames`** (`int`, défaut : `100`) : longueur maximale des séquences pour `transformer` et `gru` (`multistream` utilise 48 frames).
- **`num_blocks`** (`int`, défaut : `3`) : nombre de blocs d'attention pour `transformer`.
- **`noise_std`** (`float`, défaut : `0.008`) : écart-type du bruit gaussien 3D appliqué sur les membres actifs.
- **`rot_deg`** (`float`, défaut : `5.0`) : angle maximal de rotation 3D $SO(3)$ sur le corps ($\pm 0{,}8 \times \text{rot\_deg}$ sur chaque main).
- **`time_warp`** (`float`, défaut : `0.10`) : intensité $\alpha_{\max}$ de la distorsion temporelle sinusoïdale.
- **`save_model_path`** (`Optional[str]`, défaut : `None`) : chemin de sauvegarde du modèle `.keras` compilé (sauvegarde aussi `<nom>_classes.json`).
- **`output_json`** (`Optional[str]`, défaut : `None`) : chemin du fichier JSON où exporter le rapport d'entraînement.

### Valeur de retour
Retourne un `dict` contenant `training_info`, `dataset_stats`, `evaluation` (précisions Top-1 et Top-3), `classes` et `history`.

---

## `export_word_counts_csv`

```python
def export_word_counts_csv(
    dataset_dir: str = "dataset",
    output_csv: str = "lsfb_word_occurrences.csv",
    min_occurrences: int = 1,
    verbose: bool = True
) -> Dict[str, Any]
```

Recense tous les mots disponibles dans le dataset LSFB avec leur nombre exact d'occurrences (`rank`, `word`, `occurrences`, `percentage`, `cumulative_percentage`), génère le fichier CSV [`lsfb_word_occurrences.csv`](file:///c:/Users/romai/Documents/LSF-prog/lsfb_word_occurrences.csv) et retourne un `dict`.

---

## `list_trainable_architectures`

```python
def list_trainable_architectures() -> Dict[str, Dict[str, Any]]
```

Retourne le dictionnaire des architectures disponibles dans `TRAINABLE_ARCHITECTURES`.
