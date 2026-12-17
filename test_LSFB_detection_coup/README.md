# Reconnaissance de signes isolés — LSFB / MediaPipe / TensorFlow

Ce projet compare trois architectures de classification de signes isolés de la langue des signes de Belgique francophone (LSFB), à partir de coordonnées corporelles, manuelles et faciales extraites de vidéos. Il ne réalise pas la segmentation de phrases continues ni la traduction de phrases.

Deux parcours sont possibles : **A — tester les modèles fournis sans réentraînement** ; **B — reconstruire le dataset et entraîner les modèles**.

## 1. Organisation du projet

Placer les fichiers suivants dans un même dossier. Les chemins sont relatifs à l'emplacement des scripts, sauf indication contraire.

```text
Projet_IA/
├── README.md
├── download_lsfb.py
├── extract_dataset.py
├── split_dataset.py
├── train.py
├── predict.py
├── reconnaissance_webcam.py
├── models/
│   ├── holistic_landmarker.task
│   ├── bigru_12.keras
│   ├── bigru_12.classes.txt
│   ├── transformer_12.keras
│   ├── transformer_12.classes.txt
│   ├── konstantinidis_12.keras
│   └── konstantinidis_12.classes.txt
└── dataset_LSFB/
    ├── instances.csv
    ├── selection.csv
    ├── splits_12.csv
    └── captures_npz/
        └── BONJOUR/<id>.npz
```

Les sous-dossiers BONJOUR sont des exemples : chaque mot possède son propre dossier. Les vidéos, NPZ et CSV peuvent être générés par les scripts. Les fichiers `.keras` et `.classes.txt` sont produits par l'entraînement ou fournis avec le projet.

## 2. Installation

Installer Python (une version compatible avec TensorFlow et MediaPipe ; Python 3.12 constitue un point de départ), puis ouvrir un terminal PowerShell dans le dossier du projet. Un environnement virtuel est recommandé, mais facultatif.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Pour le test seul, installer :

```powershell
python -m pip install numpy tensorflow
```

Pour la chaîne complète, installer également :

```powershell
python -m pip install mediapipe opencv-python pandas requests lsfb-dataset
```

Vérifier que la version de MediaPipe expose `HolisticLandmarker` :

```powershell
python -c "from mediapipe.tasks.python import vision; print(vision.HolisticLandmarker)"
python -c "import tensorflow as tf; print(tf.__version__)"
```

TensorFlow 2.22.0 a été utilisé lors des expérimentations. Les versions exactes des autres bibliothèques n'ont pas été relevées ; l'installation ci-dessus n'est donc pas un verrouillage complet de l'environnement original. Un GPU n'est pas obligatoire.

## 3. Parcours A — Tester les modèles déjà entraînés

### Fichiers nécessaires

- Les scripts `predict.py`, `train.py` et `split_dataset.py` (les deux derniers sont importés par le script de prédiction).
- Les trois modèles `.keras` et leurs fichiers `.classes.txt` associés.
- Le **fichier original complet** `dataset_LSFB/splits_12.csv` issu de l'entraînement. Ne pas le régénérer ni le réduire aux seules lignes de test : le lecteur vérifie les quotas et la séparation des signeurs.
- Les 220 captures NPZ de test, aux chemins indiqués dans la colonne `path` du CSV pour les lignes dont `split` vaut `test`.

Si les NPZ de test sont fournis, les vidéos MP4, MediaPipe, `holistic_landmarker.task`, les NPZ d'entraînement et de validation, ainsi que `selection.csv` et `instances.csv` ne sont pas nécessaires à cette procédure.

### Lancer les tests

```powershell
python predict.py --model bigru
python predict.py --model transformer
python predict.py --model konstantinidis
```

Chaque commande charge un modèle existant et évalue uniquement les lignes `test` du CSV. Aucun entraînement n'est effectué. Le script affiche les prédictions individuelles, l'accuracy globale, l'accuracy équilibrée, la matrice de confusion, les résultats par classe et le temps moyen de prédiction.

### Si les NPZ de test ne sont pas fournis

Conserver le CSV de répartition original. Récupérer les vidéos correspondant aux identifiants de test (ou télécharger la sélection originale complète avec `download_lsfb.py`), puis effectuer l'extraction comme indiqué aux étapes B1 à B3. Ne pas relancer la répartition pour évaluer les modèles existants. Vérifier que tous les chemins de test du CSV sont présents. Les résultats peuvent varier si les versions de MediaPipe ou du modèle d'extraction diffèrent.

## 4. Parcours B — Reproduire la chaîne complète

### B1 — Télécharger les vidéos LSFB

Le fichier `download_lsfb.py` sélectionne des signes dans LSFB-ISOL et télécharge les clips correspondants. Vérifier en haut du script :

```python
MOTS = ["BONJOUR", "MERCI", "AVOIR", "OUI", "NON", "REGARDER",
        "BIEN", "VOIR", "COMPRENDRE", "DONNER", "POURQUOI", "APPELER"]
MAX_VIDEOS_PAR_MOT = 200
```

Puis lancer :

```powershell
python download_lsfb.py
```

Le script récupère les métadonnées `instances.csv` si nécessaire, sélectionne jusqu'à 200 vidéos par mot (seed 42 dans la version décrite), écrit `selection.csv` et télécharge les MP4 dans `dataset_LSFB/videos/<MOT>/`. Les vidéos existantes sont ignorées. La sélection CSV est réécrite à chaque exécution : conserver une copie de la sélection originale si l'objectif est de reproduire une expérience précise.

Source du dataset : https://lsfb-team.github.io/lsfb-dataset/ et https://github.com/LSFB-Team/lsfb-dataset . Respecter les conditions d'accès et de redistribution du dataset et des données dérivées.

### B2 — Préparer le modèle MediaPipe

Placer le modèle **Holistic Landmarker** au chemin `models/holistic_landmarker.task`. Utiliser de préférence exactement le fichier employé lors de l'expérience originale, à partager avec le projet si sa licence le permet. Il s'agit du modèle d'extraction de points, pas d'un des trois classifieurs `.keras`.

Documentation MediaPipe : https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker

### B3 — Extraire les coordonnées en NPZ

```powershell
python extract_dataset.py
```

Toutes les vidéos MP4 présentes dans `dataset_LSFB/videos/` sont parcourues, y compris d'éventuels anciens mots. Les captures déjà présentes sont ignorées. Pour vérifier le fonctionnement sur un petit nombre de vidéos :

```powershell
python extract_dataset.py --limit-per-word 1
```

Pour refaire toutes les captures (écrase les NPZ existants) :

```powershell
python extract_dataset.py --force
```

Le script traite chaque frame à son FPS source, sans sous-échantillonnage volontaire, avec un détecteur MediaPipe neuf pour chaque vidéo. Les captures sont enregistrées dans `dataset_LSFB/captures_npz/<MOT>/<id>.npz`. Les erreurs de lecture ou d'extraction sont signalées ; vérifier les fichiers manquants avant la répartition.

### B4 — Répartir les données

Pour une nouvelle expérience :

```powershell
python split_dataset.py
```

Le script lit `selection.csv`, vérifie les NPZ, ignore les fichiers manquants ou invalides et crée `dataset_LSFB/splits_12.csv`. Il ne déplace pas les captures. Les mots sont déduits de la sélection ; un ancien dossier MAISON n'est pas utilisé si MAISON est absent de la sélection.

Règles : 10 vidéos de test pour une classe de moins de 150 NPZ valides ; 20 à partir de 150 ; entre 1 et 10 vidéos de validation par classe ; au moins une vidéo d'entraînement par classe. Les signeurs sont disjoints entre train, validation et test. Une recherche aléatoire reproductible (seed 42) tente de limiter les exclusions et d'atteindre les quotas. Les clips excédentaires des signeurs réservés sont marqués `excluded`, jamais transférés vers l'entraînement.

Le CSV contient `path`, `label`, `signer`, `split`. Les chemins sont relatifs à `dataset_LSFB/`. Vérifier les effectifs affichés. Si aucune répartition compatible n'est trouvée, le script s'arrête. Un CSV existant est protégé : pour une nouvelle répartition, l'archiver avant de relancer. Pour reproduire la répartition originale, conserver le CSV fourni et passer directement à B5.

### B5 — Entraîner les trois architectures

```powershell
python train.py --model bigru
python train.py --model transformer
python train.py --model konstantinidis
```

Les modèles et l'ordre des classes sont sauvegardés dans `models/` sous la forme `<architecture>_12.keras` et `<architecture>_12.classes.txt` pour 12 classes. Les modèles existants ne sont pas écrasés par défaut. Pour réentraîner en les remplaçant, sauvegarder d'abord les modèles fournis puis ajouter `--force` à chaque commande souhaitée.

### B6 — Évaluer sur le test final

```powershell
python predict.py --model bigru
python predict.py --model transformer
python predict.py --model konstantinidis
```

Utiliser la même répartition pour les trois architectures. Le test ne doit pas servir à choisir les hyperparamètres ; utiliser la validation pour cela.

## 5. Rôle des fichiers Python

| Fichier | Fonction | Entrées / sorties |
|---|---|---|
| `download_lsfb.py` | Sélection et téléchargement des signes LSFB-ISOL | Métadonnées LSFB → CSV et MP4 |
| `extract_dataset.py` | Extraction MediaPipe Holistic, normalisation et quantification | MP4 + `.task` → NPZ |
| `split_dataset.py` | Contrôle des captures, répartition par signeur, lecture et validation du CSV | `selection.csv` + NPZ → `splits_12.csv` |
| `train.py` | Préparation des séquences, définition des architectures, entraînement et validation | CSV + NPZ train/val → `.keras` et `.classes.txt` |
| `predict.py` | Chargement des modèles et évaluation finale | CSV + NPZ test + modèles → métriques dans le terminal |
| `reconnaissance_webcam.py` | Reconnaissance de signes en temps réel, extraction MediaPipe Holistic, segmentation des mouvements par énergie cinétique et classification des signes | Webcam + `.task` + `.keras` + `.classes.txt` → affichage du signe prédit et de son score de confiance |

`train.py` contient aussi les couches personnalisées `SinusoidalPosition` et `SkeletalStream`, nécessaires à la désérialisation des modèles concernés. `predict.py` les importe et utilise `read_splits()` de `split_dataset.py`. Les scripts JSON annexes ne font pas partie de cette chaîne.

`reconnaissance_webcam.py` permet de tester les modèles entraînés directement avec une webcam, sans utiliser la base de données LSFB. Il reprend la méthode de normalisation et de quantification utilisée lors de l'entraînement. La segmentation des signes repose sur le calcul de l'énergie cinétique des mains afin de détecter automatiquement le début et la fin d'un signe. Le modèle Transformer est utilisé par défaut.

## 6. Format des données et prétraitement

Chaque capture NPZ contient deux tableaux `int16` :

| Clé | Dimensions | Contenu |
|---|---|---|
| `landmarks_q` | `(N, 85, 3)` | 85 points XYZ par frame |
| `blendshapes_q` | `(N, 16)` | 16 scores d'expression faciale par frame |

`N` est le nombre de frames de la vidéo. Les 85 points sont ordonnés ainsi : corps (0–7), main gauche (8–28), main droite (29–49), visage (50–84). Le cou est défini comme le milieu des épaules. X et Y sont recentrés au cou et divisés par la distance 3D entre les épaules. Z est recentré au cou pour le corps ; pour les mains, le Z relatif est translaté via le Z du poignet de Pose puis recentré au cou ; le Z du visage reste brut. Les profondeurs ne constituent donc pas un repère 3D homogène. Les points absents sont mis à zéro.

Les valeurs sont multipliées par 10 000, arrondies et stockées en `int16`. Les valeurs hors plage ou non finies sont remplacées par zéro. À la lecture, les modèles utilisent des `float32` divisés par 10 000 : 255 coordonnées + 16 blendshapes = **271 caractéristiques par frame**. Les séquences ont une longueur variable ; le padding de fin vaut -10 et est masqué. Aucun facteur 10 supplémentaire sur Z n'est appliqué (contrairement à l'extraction JSON annexe). Les NPZ ne stockent pas les timestamps ni le FPS.

## 7. Architectures et paramètres d'entraînement

- **Bi-GRU (`bigru`)** : GRU bidirectionnel de 32 unités par direction, dropout 0,2, sortie softmax.
- **Transformer (`transformer`)** : projection de dimension 64, encodage positionnel sinusoïdal, un bloc d'attention à 4 têtes (dimension 16 par tête), réseau feed-forward de dimension 128, connexions résiduelles et normalisation, moyenne temporelle masquée, dropout 0,2 et sortie softmax.
- **SLR multi-flux (`konstantinidis`)** : adaptation inspirée de Konstantinidis et al., et non reproduction exacte de leur architecture. Cinq flux (corps, main gauche, main droite, visage et géométrie XY), chacun traité par un LSTM de 32 unités, dropout 0,2 et softmax. Fusion tardive par moyenne des probabilités. Les flux géométriques utilisent des distances et des indicateurs de validité.

| Paramètre | Valeur commune |
|---|---|
| Optimiseur | Adam |
| Learning rate | 0,001 |
| Fonction de perte | Sparse categorical crossentropy |
| Batch size | 16 |
| Nombre maximal d'époques | 60 |
| Early stopping | Patience 10, sur `val_loss`, restauration des meilleurs poids |
| Seed | 42 |
| Pondération des classes | N_train / (nombre de classes × effectif de la classe) |
| Augmentation de données | Aucune |

## 8. Évaluation et reproductibilité

L'accuracy globale est la proportion de bonnes prédictions. L'accuracy équilibrée est la moyenne des taux de reconnaissance par classe : elle donne le même poids à chaque signe malgré les effectifs de test différents. La matrice de confusion place les classes réelles en lignes et les classes prédites en colonnes. Le temps moyen mesure l'appel au modèle pour une vidéo, après échauffement, hors extraction MediaPipe, lecture des NPZ et chargement du modèle.

Le vocabulaire de référence comprend 12 mots : APPELER, AVOIR, BIEN, BONJOUR, COMPRENDRE, DONNER, MERCI, NON, OUI, POURQUOI, REGARDER, VOIR. Le test de référence comprend 220 vidéos (10 pour BONJOUR et MERCI, 20 pour chacun des dix autres mots). Les effectifs train/validation dépendent des exclusions liées aux signeurs : consulter le CSV réel plutôt qu'une estimation théorique.

Pour reproduire fidèlement les résultats, conserver ensemble les modèles, leurs fichiers de classes, la sélection, la répartition originale, les NPZ et les versions des bibliothèques. La seed seule ne garantit pas des poids identiques entre matériels ou versions. Les temps d'inférence dépendent de la machine.

## 9. Problèmes courants

| Message / problème | Action |
|---|---|
| `ModuleNotFoundError` | Installer les dépendances avec le même interpréteur Python que celui utilisé pour lancer les scripts. |
| Modèle MediaPipe absent | Vérifier `models/holistic_landmarker.task`. |
| NPZ absent | Vérifier le chemin relatif dans le CSV ; télécharger et extraire le clip correspondant. |
| Répartition déjà existante | Conserver le CSV original pour tester les modèles fournis ; l'archiver uniquement pour une nouvelle expérience. |
| Modèle déjà présent | Utiliser `predict.py` pour le tester ; `train.py --force` uniquement pour le remplacer volontairement. |
| Ordre des classes incompatible | Rétablir le fichier `.classes.txt` et le CSV associés au modèle original. |
| Aucune répartition trouvée | Vérifier les effectifs et les signeurs ; la recherche ne garantit pas de trouver toute solution possible. |

Avant diffusion, vérifier les droits de partage des vidéos, des NPZ dérivés et des modèles, et ne publier que les fichiers autorisés.
