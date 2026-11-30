# Référence API : `tune.py`

Module d'évaluation quantitative vectorisée et d'optimisation continue des hyperparamètres de segmentation sur un corpus multi-vidéos.

---

## `evaluate_dataset`

```python
def evaluate_dataset(
    annotations_source: Union[Dict[str, Any], str],
    params: Optional[Union[Dict[str, Any], str]] = None,
    tolerance_sec: float = 0.35,
    fps_override: Optional[float] = None,
    output_json: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]
```

Évalue un jeu d'hyperparamètres sur un fichier ou dictionnaire d'annotations de vérité terrain multi-vidéos et retourne un `dict` contenant le score global (`global_macro_score`), les métriques moyennes (`macro_f1`, `macro_iou`, `macro_count_accuracy`) et le détail par vidéo (`per_video_breakdown`).

---

## `tune_parameters`

```python
def tune_parameters(
    annotations_source: Union[Dict[str, Any], str],
    output_json: Optional[str] = "best_asl_multi_segmentation_params.json",
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fast_mode: bool = False,
    maxiter: Optional[int] = None,
    popsize: Optional[int] = None,
    tolerance_sec: float = 0.35,
    fps_override: Optional[float] = None,
    seed: int = 42,
    verbose: bool = True
) -> Dict[str, Any]
```

Optimise les 10 hyperparamètres de segmentation dans un espace continu borné (`PARAMETER_BOUNDS`) par évolution différentielle (`scipy.optimize.differential_evolution`) suivie d'une descente directionnelle de Powell (`scipy.optimize.minimize`), sauvegarde la meilleure configuration à chaque amélioration dans `output_json` et retourne le dictionnaire complet des résultats.

---

## `evaluate_single_video`

```python
def evaluate_single_video(
    predicted_segments: List[Dict[str, Any]],
    gt_segments: List[Dict[str, Any]],
    tolerance_sec: float = 0.35
) -> Dict[str, Any]
```

Calcule de manière vectorisée (NumPy) les métriques `f1`, `precision`, `recall`, `mean_iou`, `count_accuracy` et `score` entre une liste de segments prédits et la vérité terrain d'une vidéo.
