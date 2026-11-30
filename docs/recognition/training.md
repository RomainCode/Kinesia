# Module d'entraînement (`train.py`)

Le module [`train.py`](file:///c:/Users/romai/Documents/LSF-prog/train.py) unifie l'entraînement de toutes les architectures de reconnaissance de signes (`multistream`, `multistream_paper`, `transformer`, `gru`). Il génère automatiquement le fichier modèle `.keras`, son vocabulaire `_classes.json` (utilisables directement par [`predict.py`](../inference/pipeline.md)) ainsi qu'un rapport d'entraînement sous forme de `dict` ou de fichier `.json`.

---

## 1. Pipeline d'entraînement et d'augmentation 3D

```mermaid
flowchart TD
    DS["Dataset LSFB (test_LSFB/dataset)<br/>Corps 33 pts + main gauche 21 pts + main droite 21 pts"] --> SPLIT["Séparation stricte train / test (80 % / 20 %)<br/>au niveau des vidéos (aucune fuite de données)"]
    
    SPLIT --> AUG["Augmentation géométrique 3D (train uniquement)<br/>• Distorsion temporelle (time warping)<br/>• Rotation 3D aléatoire SO(3)<br/>• Mise à l'échelle isotrope<br/>• Bruit gaussien"]
    
    AUG --> BUILD["Choix de l'architecture (train.py)"]
    
    subgraph "Architectures disponibles"
        BUILD --> A1["model='multistream'<br/>12 flux : 6 LSTM + 6 MLP LDS + méta-apprenant"]
        BUILD --> A2["model='multistream_paper'<br/>8 flux : 12 joints corps + main dominante"]
        BUILD --> A3["model='transformer'<br/>Transformer Pro + masquage + warmup cosine"]
        BUILD --> A4["model='gru'<br/>Bi-GRU résiduel 3 couches + attention temporelle"]
    end
    
    A1 & A2 & A3 & A4 --> FIT["Entraînement et évaluation"]
    FIT --> SAVE["Sauvegarde automatique<br/>• Modèle compilé (.keras)<br/>• Vocabulaire (_classes.json)<br/>• Rapport dict / JSON (Top-1, Top-3)"]
```

---

## 2. Les 4 transformations d'augmentation 3D

Pour améliorer la généralisation sur de nouveaux signeurs sans surapprentissage, [`augment_skeleton_3d`](file:///c:/Users/romai/Documents/LSF-prog/train.py#L173-L216) génère des variations synthétiques uniquement sur l'ensemble d'entraînement :

1. **Distorsion temporelle (*time warping*)** : fait varier légèrement la vitesse d'exécution du geste avec un coefficient aléatoire $\alpha \in [-\alpha_{\max}, +\alpha_{\max}]$ :

$$
t' = \text{clip}\left(t + \alpha \sin(\pi t), 0, 1\right)
$$

2. **Rotation 3D dans $SO(3)$** : applique une rotation tridimensionnelle d'angles faibles ($\pm 5^\circ$) pour simuler différents angles de caméra.
3. **Mise à l'échelle spatiale** : multiplie les coordonnées par un facteur $s \in [0.92, 1.08]$ pour simuler différentes morphologies.
4. **Bruit gaussien** : ajoute un léger bruit $\epsilon \sim \mathcal{N}(0, \sigma^2)$ ($\sigma = 0.008$) sur les articulations actives.

---

## 3. Choisir une liste sélective de mots à l'aide du CSV d'occurrences

### A. Générer et consulter le fichier [`lsfb_word_occurrences.csv`](file:///c:/Users/romai/Documents/LSF-prog/lsfb_word_occurrences.csv)

Pour connaître tous les mots disponibles dans le dataset (**3 524 mots uniques** sur **52 015 vidéos**) et leur nombre d'exemples :

```bash
python train.py --export_words_csv lsfb_word_occurrences.csv
```

Aperçu des premières lignes de [`lsfb_word_occurrences.csv`](file:///c:/Users/romai/Documents/LSF-prog/lsfb_word_occurrences.csv) :

| `rank` | `word` | `occurrences` | `percentage` | `cumulative_percentage` |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `AUSSI` | 1391 | 2.6742 | 2.67 |
| 2 | `LS` | 1373 | 2.6396 | 5.31 |
| 3 | `OUI` | 964 | 1.8533 | 7.17 |
| 4 | `AVOIR` | 709 | 1.3631 | 8.53 |
| 5 | `QUOI` | 618 | 1.1881 | 9.72 |
| 6 | `NON` | 576 | 1.1074 | 10.83 |

### B. Trois façons de sélectionner vos mots d'entraînement

1. **En ligne de commande avec `--words`** :
   ```bash
   python train.py --model multistream --words OUI NON MERCI BONJOUR SOURD COMPRENDRE --epochs 30
   ```
2. **Avec un fichier `.csv`, `.json` ou `.txt` (`--words_file`)** :
   ```bash
   python train.py --model transformer --words_file ma_selection.csv --epochs 40
   ```
3. **En Python avec `selected_words=...`** :
   Passez une liste Python `["OUI", "NON", "MERCI"]` ou le chemin d'un fichier au paramètre `selected_words` de [`train.train_model`](file:///c:/Users/romai/Documents/LSF-prog/train.py#L842-L970).

---

## 4. Utilisation en Python

```python
import train

# 1. Entraîner sur une liste sélective de mots
mes_mots = ["OUI", "NON", "SOURD", "ENTENDANT", "COMPRENDRE", "POURQUOI", "MERCI", "AUJOURD-HUI"]
report = train.train_model(
    architecture="multistream",
    selected_words=mes_mots,
    max_samples_per_class=200,
    augment_factor=2,
    epochs=40,
    batch_size=32,
    save_model_path="test_LSFB/mon_modele_selectif.keras",
    output_json="training_report_selectif.json"
)

print(f"Précision Top-1 : {report['evaluation']['test_top1_accuracy_pct']} %")
print(f"Précision Top-3 : {report['evaluation']['test_top3_accuracy_pct']} %")

# 2. Ou entraîner sur les N mots les plus fréquents (top_n_classes)
report_tf  = train.train_model(architecture="transformer", top_n_classes=50, epochs=40)
report_gru = train.train_model(architecture="gru", top_n_classes=50, epochs=40)
```

---

## 5. Utilisation en ligne de commande

```bash
# Lister les architectures entraînables
python train.py --list_architectures

# Entraîner le modèle Multi-Stream (12 flux) sur 200 mots avec augmentation x2
python train.py --model multistream --top_n 200 --max_samples 0 --augment_factor 2 --epochs 60

# Entraîner le modèle Transformer Pro sur 50 mots
python train.py --model transformer --top_n 50 --augment_factor 2 --epochs 45

# Entraîner le modèle Bi-GRU résiduel sur 50 mots
python train.py --model gru --top_n 50 --augment_factor 2 --epochs 45
```
