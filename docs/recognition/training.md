# Module d'entraînement (`train.py`)

Le module [`train.py`](file:///c:/Users/romai/Documents/LSF-prog/train.py) unifie l'entraînement de toutes les architectures de reconnaissance de signes (`multistream`, `multistream_paper`, `transformer`, `gru`). Il génère automatiquement le fichier modèle `.keras`, son vocabulaire `_classes.json` (utilisables directement par [`predict.py`](../inference/pipeline.md)) ainsi qu'un rapport d'entraînement sous forme de `dict` ou de fichier `.json`.

---

## 1. Pipeline d'entraînement et d'augmentation 3D

```mermaid
flowchart LR
    DS["Dataset LSFB"] --> SP["Split 80 / 20<br/>(par vidéo)"]
    SP --> AUG["Augmentation 3D<br/>(train seul)"]
    AUG --> FIT["Entraînement<br/>(MS / TF / GRU)"]
    FIT --> OUT[".keras +<br/>_classes.json"]
```

---

## 2. Les 4 transformations d'augmentation 3D et le rééquilibrage des classes

Pour améliorer la généralisation sur de nouveaux signeurs sans surapprentissage, [`augment_skeleton_3d`](file:///c:/Users/romai/Documents/LSF-prog/train.py#L187-L229) génère des variations synthétiques **uniquement sur l'ensemble d'entraînement (80 %)** après séparation stratifiée au niveau des vidéos (le jeu de test de 20 % reste strictement intact).

### Taux d'augmentation par défaut (`augment_factor = 2`)
- Par défaut, **`augment_factor = 2`** : chaque vidéo d'entraînement produit **1 séquence originale + (`augment_factor - 1`) = 1 variation synthétique 3D**, ce qui double la taille du jeu d'entraînement (`augment_factor = 1` désactive l'augmentation).
- **Adaptation selon l'architecture** : pour `multistream` et `multistream_paper`, les séquences sont rééchantillonnées à exactement **48 frames** lors de l'augmentation ; pour `transformer` et `gru`, elles conservent leur longueur native (`target_frames=None`) avant le padding à `max_frames = 100`.

### Chaîne des 4 transformations 3D appliquées séquentiellement
1. **Distorsion temporelle (*time warping*)** : fait varier non linéairement la vitesse d'exécution du geste avec un coefficient aléatoire $\alpha \in [-\alpha_{\max}, +\alpha_{\max}]$ (défaut : `time_warp = 0.10`, soit $\pm 10\,\%$) :

$$
t' = \text{clip}\left(t + \alpha \sin(\pi t), 0, 1\right)
$$

2. **Rotation 3D dans $SO(3)$** : applique une matrice de rotation tridimensionnelle $R = R_z R_y R_x$ d'angles faibles sur le corps ($\pm \text{rot\_deg}$, défaut : **$\pm 5^\circ$**) et des rotations indépendantes plus douces sur chaque main ($\pm 0{,}8 \times \text{rot\_deg}$, défaut : **$\pm 4^\circ$**) pour simuler les variations d'angle de caméra et d'orientation du poignet.
3. **Mise à l'échelle spatiale isotrope** : multiplie conjointement le corps et les deux mains par un même facteur aléatoire $s \in [0{,}92, 1{,}08]$ pour simuler différentes morphologies et distances à la caméra.
4. **Bruit gaussien (*jittering* capteur)** : ajoute un léger bruit $\epsilon \sim \mathcal{N}(0, \sigma^2)$ (défaut : `noise_std = 0.008`) uniquement sur les membres actifs (détectés non nuls).

### Rééquilibrage automatique de la longue traîne (`sample_weight`)
Pour les grands vocabulaires (200 à 500 classes) où les classes rares disposent de moins de vidéos que les classes fréquentes, [`train_model`](file:///c:/Users/romai/Documents/LSF-prog/train.py#L1004-L1294) conserve un facteur d'augmentation uniforme (évitant la duplication excessive et l'allongement des époques) et applique une **pondération adoucie par racine carrée** dans la fonction de coût :

$$
w_c = \frac{\sqrt{N_{\max} / N_c}}{\frac{1}{C} \sum_{k=1}^{C} \sqrt{N_{\max} / N_k}}
$$

Chaque classe rare contribue ainsi équitablement au gradient sans temps de calcul supplémentaire.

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
   Passez une liste Python `["OUI", "NON", "MERCI"]` ou le chemin d'un fichier au paramètre `selected_words` de [`train.train_model`](file:///c:/Users/romai/Documents/LSF-prog/train.py#L1004-L1294).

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

# Entraîner le modèle Multi-Stream (12 flux, sans bottleneck) sur 500 mots avec augmentation x2
python train.py --model multistream --top_n 500 --max_samples 0 --augment_factor 2 --epochs 35 --save_model test_LSFB/lsfb_multistream_500_nobottleneck.keras

# Reprendre l'entraînement / fine-tuner un modèle déjà pré-entraîné (--resume)
python train.py --model multistream --resume test_LSFB/lsfb_multistream_500_nobottleneck.keras --epochs 15 --lr 0.00002

# Entraîner le modèle Transformer Pro sur 50 mots
python train.py --model transformer --top_n 50 --augment_factor 2 --epochs 45

# Entraîner le modèle Bi-GRU résiduel sur 50 mots
python train.py --model gru --top_n 50 --augment_factor 2 --epochs 45
```
