# Datasets et vocabulaires (LSFB)

Cette page présente le corpus de langue des signes utilisé pour l'entraînement des modèles, le fichier d'inventaire CSV des mots et les dictionnaires de classes JSON.

---

## 1. Origine des données (corpus LSFB)

Les modèles de reconnaissance sont entraînés sur le corpus **LSFB** (*Langue des Signes de Belgique Francophone*, université de Namur), qui rassemble des séquences de signeurs natifs sous forme de coordonnées squelettiques 3D pré-extraites :

```text
test_LSFB/dataset/
├── instances.csv          # Métadonnées (identifiant vidéo, mot signé, signeur)
└── poses_raw/
    ├── pose/              # Séquences .npy du corps (T, 33, 3)
    ├── left_hand/         # Séquences .npy de la main gauche (T, 21, 3)
    └── right_hand/        # Séquences .npy de la main droite (T, 21, 3)
```

---

## 2. Inventaire complet des mots ([`lsfb_word_occurrences.csv`](file:///c:/Users/romai/Documents/LSF-prog/lsfb_word_occurrences.csv))

Le fichier [`lsfb_word_occurrences.csv`](file:///c:/Users/romai/Documents/LSF-prog/lsfb_word_occurrences.csv) recense les **3 524 mots uniques** présents dans les **52 015 vidéos** du dataset, triés du plus fréquent au plus rare.

Vous pouvez le régénérer à tout moment avec :
```bash
python train.py --export_words_csv lsfb_word_occurrences.csv
```

---

## 3. Fichiers de vocabulaire prédéfinis (`classes_*.json`)

Trois vocabulaires prêts à l'emploi sont fournis dans `test_LSFB/` :

| Fichier | Nombre de mots | Usage |
| :--- | :---: | :--- |
| [`classes_10.json`](file:///c:/Users/romai/Documents/LSF-prog/test_LSFB/classes_10.json) | **10 mots** | Tests rapides et modèle `transformer_base` |
| [`classes_50.json`](file:///c:/Users/romai/Documents/LSF-prog/test_LSFB/classes_50.json) | **50 mots** | Vocabulaire courant pour `transformer`, `gru` et `multistream_paper` |
| [`classes_200.json`](file:///c:/Users/romai/Documents/LSF-prog/test_LSFB/classes_200.json) | **200 mots** | Vocabulaire étendu utilisé par défaut par le modèle `multistream` |

Lorsqu'un nouveau modèle est entraîné via [`train.py`](training.md), son propre fichier `<nom_modele>_classes.json` est automatiquement créé à côté du fichier `.keras`.
