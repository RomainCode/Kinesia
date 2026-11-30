# Calibration et tuning (`tune.py`)

Le module [`tune.py`](file:///c:/Users/romai/Documents/LSF-prog/tune.py) permet d'évaluer et d'optimiser automatiquement les 10 hyperparamètres de segmentation temporelle sur un jeu de vidéos annotées.

Au lieu d'utiliser une grille de valeurs figées à la main, [`tune.py`](file:///c:/Users/romai/Documents/LSF-prog/tune.py) définit uniquement un **encadrement continu `[min, max]`** (`PARAMETER_BOUNDS`) et minimise la fonction de coût $J(\theta) = -\text{Score}(\theta)$ à l'aide de deux algorithmes continus de `scipy.optimize` :
1. **Évolution différentielle** (`differential_evolution` avec échantillonnage par hypercube latin) pour explorer l'espace à 10 dimensions.
2. **Descente directionnelle de Powell** (`minimize(method="Powell")`) pour converger finement vers l'optimum local.

---

## 1. Fonction de coût et score composite

Pour évaluer un vecteur d'hyperparamètres $\theta$, on calcule trois métriques complémentaires :

$$
\text{Score}(\theta) = 0.40 \times F_1 + 0.40 \times \text{IoU} + 0.20 \times \text{CountAccuracy}
$$

1. **$F_1$-score temporel ($40\,\%$)** : précision et rappel sur les instants de début et de fin des signes (tolérance de $\pm 0.35\text{ s}$ par défaut).
2. **IoU temporelle moyenne ($40\,\%$)** : taux de chevauchement entre chaque segment prédit et le segment réel annoté.
3. **Exactitude de comptage ($20\,\%$)** : pénalise l'écart entre le nombre de signes prédits $N_{\text{pred}}$ et le nombre réel $N_{\text{gt}}$ :

$$
\text{CountAccuracy} = \max\left(0, 1.0 - \frac{|N_{\text{pred}} - N_{\text{gt}}|}{N_{\text{gt}}}\right)
$$

---

## 2. Utilisation en Python

```python
import tune

# 1. Évaluer un fichier de paramètres existant
report = tune.evaluate_dataset(
    annotations_source="boston_siblings_multi_gt.json",
    params="best_asl_multi_segmentation_params.json"
)
print("Score global :", report["global_macro_score"])

# 2. Lancer une optimisation continue dans les intervalles [min, max]
best = tune.tune_parameters(
    annotations_source="boston_siblings_multi_gt.json",
    output_json="best_asl_multi_segmentation_params.json",
    maxiter=18,
    popsize=6
)
```

---

## 3. Utilisation en ligne de commande

### Évaluer les paramètres actuels (`--eval_only`)

```bash
python tune.py \
    --annotations boston_siblings_multi_gt.json \
    --eval_only best_asl_multi_segmentation_params.json
```

Résultat sur le corpus annoté (*Boston-LA* + *Siblings*, 1 233 signes) :
```text
========================================================================
RÉSULTATS D'ÉVALUATION MULTI-VIDÉOS (SCORE GLOBAL = 0.7202)
========================================================================
Macro F1-Score       : 0.9465
Macro IoU            : 0.3550
Macro Count Accuracy : 0.9979
Signes Détectés      : 1235 / 1233 GT
------------------------------------------------------------------------
Vidéo                        | F1      | IoU     | Signes (Préd / GT)   | Score
------------------------------------------------------------------------
boston-la.mp4                | 0.937   | 0.355   | 876 / 875            | 0.7164
siblings_1066_small_0.mp4    | 0.956   | 0.355   | 359 / 358            | 0.7239
========================================================================
```

### Lancer une nouvelle optimisation continue

```bash
# Mode rapide (~360 évaluations)
python tune.py --annotations boston_siblings_multi_gt.json --fast

# Mode complet personnalisable (--maxiter et --popsize)
python tune.py --annotations boston_siblings_multi_gt.json --maxiter 20 --popsize 6
```
