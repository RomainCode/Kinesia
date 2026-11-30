# Module `segment.py`

Le module [`segment.py`](file:///c:/Users/romai/Documents/LSF-prog/segment.py) réalise la **deuxième étape** du pipeline : il détecte les frontières temporelles des signes et isole les périodes de repos.

Il a deux caractéristiques importantes :
- Il accepte directement en entrée le **dictionnaire `dict`** ou le **fichier `.json`** produit par [`extract.py`](engine.md) (ou un chemin vidéo `.mp4`).
- **Il ne découpe pas de fichiers `.mp4` par défaut** (`export_clips=False`), ce qui permet à [`predict.py`](../inference/pipeline.md) d'utiliser directement le dictionnaire ou le JSON de segmentation.

---

## 1. Utilisation en Python

### Signature de `segment_video`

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

### Exemple à partir du `dict` de `extract.py`
```python
import extract
import segment

# 1. Extraction géométrique
coords = extract.extract_coordinates("bonjour-3.mp4")

# 2. Segmentation temporelle en mémoire (aucun fichier .mp4 créé)
seg = segment.segment_video(coords, output_json="bonjour_segments.json")

print("Signes extraits :", seg["summary"]["total_signs"])
for s in seg["signs"]:
    print(f"#{s['sign_id']:02d} | frames [{s['start_frame']} -> {s['end_frame']}] | {s['start_time']}s -> {s['end_time']}s")
```

---

## 2. Utilisation en ligne de commande

### Options principales

| Argument | Description | Défaut |
| :--- | :--- | :---: |
| `input_source` | Fichier JSON de coordonnées (`extract.py`) ou vidéo (`.mp4`) | *Obligatoire* |
| `-o`, `--output` | Fichier JSON de segmentation en sortie | `<nom>_segments.json` |
| `--params` | Fichier JSON d'hyperparamètres personnalisés | `best_asl_multi_segmentation_params.json` |
| `--export_clips` | Découpe également chaque signe en clip vidéo `.mp4` | `False` |
| `--clips_dir` | Dossier d'exportation si `--export_clips` est activé | `detected_signs/` |
| `--padding_frames` | Frames de marge si `--export_clips` est activé | `5` |
| `--no_cache` | Ignore le cache `.landmarks.pkl` | `False` |
| `--stdout` | Affiche le JSON brut sur la sortie standard | `False` |
| `-q`, `--quiet` | Mode silencieux | `False` |

### Exemples

```bash
# Segmenter depuis le JSON produit par extract.py
python segment.py bonjour_coords.json -o bonjour_segments.json

# Segmenter directement depuis une vidéo
python segment.py bonjour-3.mp4 -o bonjour_segments.json

# Exporter aussi les clips vidéo .mp4 si souhaité
python segment.py bonjour-3.mp4 -o bonjour_segments.json --export_clips
```

---

## 3. Structure du dictionnaire et du JSON de sortie

```json
{
  "video_info": {
    "file_name": "bonjour-3.mp4",
    "file_path": "c:\\Users\\romai\\Documents\\LSF-prog\\bonjour-3.mp4",
    "fps": 25.0,
    "total_frames": 324,
    "duration_sec": 12.96,
    "resolution": { "width": 640, "height": 480 }
  },
  "summary": {
    "total_signs": 12,
    "total_signing_sec": 4.2,
    "signing_ratio": 0.3241,
    "total_resting_sec": 7.12,
    "resting_ratio": 0.5494,
    "mean_sign_duration_sec": 0.35
  },
  "signs": [
    {
      "sign_id": 1,
      "start_frame": 18,
      "end_frame": 31,
      "start_time": 0.72,
      "end_time": 1.24,
      "duration": 0.52,
      "avg_energy": 1.1,
      "peak_energy": 2.34,
      "dominant_hand": "right"
    }
  ],
  "resting_intervals": [
    {
      "rest_id": 1,
      "start_frame": 0,
      "end_frame": 18,
      "start_time": 0.0,
      "end_time": 0.72,
      "duration": 0.72
    }
  ]
}
```
