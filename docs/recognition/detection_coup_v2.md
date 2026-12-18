# Approche V2 : chaîne améliorée (`test_LSFB_detection_coup/`)

!!! info "Contexte des travaux d'amélioration"
    Parallèlement au pipeline principal (`extract.py` / `segment.py` / `train.py` / `predict.py` / `server/app.py`), notre équipe a travaillé sur une **version améliorée et autonome** dans le répertoire `test_LSFB_detection_coup/`. L'objectif était de renforcer la qualité de la détection visuelle, la rigueur de la séparation des données et la détection temps réel par webcam.

---

## 1. Principaux axes d'amélioration étudiés

Par rapport au pipeline principal V1, la version `test_LSFB_detection_coup/` introduit cinq évolutions majeures :

1. **Représentation visuelle enrichie (271D)** : intégration de **35 repères faciaux** et de **16 scores d'expressions faciales (*blendshapes*)** en plus du haut du corps et des deux mains, avec normalisation par la distance 3D inter-épaules et quantification compacte en **NPZ `int16`** ([détails complets](../segmentation/extraction_v2.md)).
2. **Séparation stricte par signeur (`split_dataset.py`)** : répartition reproductible (seed `42`) garantissant que les **signeurs sont totalement disjoints** entre `train`, `val` et `test`, sans jamais transférer les clips excédentaires (`excluded`) vers l'entraînement.
3. **Comparaison équitable de trois architectures légères (`train.py`)** : entraînement sur exactement la même répartition (`splits_12.csv`), avec masquage explicite du padding (`PAD = -10.0`), pondération automatique des classes et *early stopping* sur `val_loss`.
4. **Flux géométriques robustes aux occultations (`SkeletalStream`)** : calcul de distances point-point et point-droite dans le plan $(X, Y)$ assorties d'**indicateurs binaires de validité** pour ne pas perturber le réseau lorsqu'une main ou une articulation est masquée.
5. **Détection causale temps réel à la webcam (`reconnaissance_webcam.py`)** : segmentation à la volée par **énergie cinétique 2D lissée** avec hystérésis (`--start-energy` / `--stop-energy`), pré-tampon glissant et rééchantillonnage temporel au **plus proche voisin** (sans interpoler de faux points intermédiaires).

```mermaid
flowchart LR
    DL["1. download_lsfb.py<br/>Clips LSFB-ISOL (12 mots)"] --> EX["2. extract_dataset.py<br/>85 pts + 16 blendshapes (NPZ)"]
    EX --> SP["3. split_dataset.py<br/>Split disjoint par signeur"]
    SP --> TR["4. train.py<br/>Bi-GRU / Transformer / Konstantinidis"]
    TR --> PR["5. predict.py<br/>Évaluation sur 220 clips test"]
    TR --> WC["6. reconnaissance_webcam.py<br/>Segmentation causale & webcam"]
```

---

## 2. Organisation des scripts (`test_LSFB_detection_coup/`)

| Script | Rôle | Entrées → Sorties |
| :--- | :--- | :--- |
| `download_lsfb.py` | Sélection et téléchargement de 12 signes LSFB-ISOL (jusqu'à 200 vidéos/mot) | Métadonnées LSFB → `selection.csv` + vidéos `.mp4` |
| `extract_dataset.py` | Extraction MediaPipe Holistic, normalisation et quantification `int16` | `.mp4` + `.task` → `dataset_LSFB/captures_npz/*.npz` |
| `split_dataset.py` | Contrôle des NPZ et répartition sans fuite de signeurs | `selection.csv` + NPZ → `dataset_LSFB/splits_12.csv` |
| `train.py` | Définition des 3 architectures (`SinusoidalPosition`, `SkeletalStream`) et entraînement | `splits_12.csv` + NPZ train/val → `models/<arch>_12.keras` + `.classes.txt` |
| `predict.py` | Évaluation finale sur le split `test` (accuracy globale, équilibrée, matrice de confusion, latence) | `splits_12.csv` + NPZ test + `.keras` → métriques console |
| `reconnaissance_webcam.py` | Inférence temps réel sur webcam avec détection causale de début/fin de signe | Webcam + `.task` + `.keras` → signe prédit + confiance |

---

## 3. Architectures comparées sur 271 caractéristiques

Toutes les architectures consomment des séquences de longueur variable `(None, 271)` déquantifiées en `float32`, avec masquage du padding (`-10.0`) :

- **Bi-GRU (`bigru`)** : couche `Masking` → `Bidirectional(GRU(32))` → `Dropout(0.2)` → `Dense(12, softmax)`.
- **Transformer (`transformer`)** : projection `Dense(64)` → encodage `SinusoidalPosition` → bloc `MultiHeadAttention` (4 têtes, `key_dim=16`, masque de padding explicite) + FFN (`128` → `64`) avec connexions résiduelles et `LayerNormalization` → `GlobalAveragePooling1D` masqué → `Dense(12, softmax)`.
- **SLR multi-flux (`konstantinidis`)** : adaptation légère inspirée de Konstantinidis et al., découpant l'entrée en **5 flux parallèles** via la couche personnalisée `SkeletalStream` (**corps** 24D, **main gauche** 66D, **main droite** 66D, **visage + blendshapes** 121D et **géométrie XY + masques de validité** 62D). Chaque flux passe dans un `LSTM(32)` + `Dropout(0.2)` + `Dense(12, softmax)`, puis les probabilités sont combinées par **fusion tardive** (`Average`).

### Paramètres d'entraînement communs

| Paramètre | Valeur |
| :--- | :--- |
| **Vocabulaire de référence (12 signes)** | `APPELER`, `AVOIR`, `BIEN`, `BONJOUR`, `COMPRENDRE`, `DONNER`, `MERCI`, `NON`, `OUI`, `POURQUOI`, `REGARDER`, `VOIR` |
| **Jeu de test final** | 220 vidéos (signeurs strictement disjoints du train/val) |
| **Optimiseur / Perte** | `Adam(lr=0.001)` / `sparse_categorical_crossentropy` |
| **Batch size / Époques max** | `16` / `60` (avec `EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)`) |
| **Pondération des classes** | $N_{\text{train}} / (N_{\text{classes}} \times n_c)$ |
| **Augmentation / Seed** | Aucune / `42` |

---

## 4. Segmentation causale temps réel à la webcam (`reconnaissance_webcam.py`)

Pour tester les modèles entraînés en conditions réelles sans découpage préalable, `reconnaissance_webcam.py` implémente une **machine à états causale** basée sur l'énergie cinétique 2D des poignets ($v_w$) et du bout des doigts ($v_f$) :

$$E(t) = \max_{\text{main} \in \{G, D\}} \frac{1}{2}\left(v_w^2 + 0{,}3\, v_f^2\right)$$

1. **Lissage exponentiel** de l'énergie ($\tau = 0{,}08\text{ s}$) et **pré-tampon circulaire** de $0{,}25\text{ s}$ pour capturer l'amorce du geste.
2. **Détection par hystérésis** : attente d'immobilité (`E <= --stop-energy` pendant `--stop-hold`), déclenchement lorsque `E >= --start-energy` pendant `--start-hold`, puis clôture du signe dès le retour au repos (ou timeout `--max-duration`).
3. **Adaptation temporelle sans artefacts** : rééchantillonnage vers `--target-fps` (défaut `50` FPS) par **plus proche voisin** afin de ne jamais synthétiser de coordonnées intermédiaires inexistantes.
4. **Classification et filtrage** : inférence par le modèle choisi (`transformer` par défaut) et affichage du mot si la confiance dépasse `--confidence` (défaut `0.60`).

---

## 5. Guide d'exécution rapide

Toutes les commandes suivantes s'exécutent depuis le dossier `test_LSFB_detection_coup/` :

```bash
cd test_LSFB_detection_coup

# Parcours A — Évaluer directement les 3 modèles fournis sur le split test (220 clips)
python predict.py --model bigru
python predict.py --model transformer
python predict.py --model konstantinidis

# Tester la reconnaissance en direct avec la webcam
python reconnaissance_webcam.py --model transformer

# Parcours B — Reproduire la chaîne complète (téléchargement -> NPZ -> split -> entraînement)
python download_lsfb.py
python extract_dataset.py
python split_dataset.py
python train.py --model transformer --force
```

!!! tip "Documentation détaillée dans le dossier"
    Le fichier `test_LSFB_detection_coup/README.md` détaille l'ensemble des règles de reproductibilité, la protection contre l'écrasement des splits/modèles et le guide de dépannage spécifique à cette branche expérimentale.
