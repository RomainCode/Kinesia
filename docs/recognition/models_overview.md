# Vue d'ensemble des architectures de reconnaissance

Le projet propose trois familles de réseaux de neurones profonds pour classifier les signes isolés à partir de leurs coordonnées squelettiques 3D. Toutes ces architectures sont entraînables via [`train.py`](training.md) et interchangeables à l'inférence dans [`predict.py`](../inference/pipeline.md).

!!! tip "Chaîne expérimentale améliorée (`test_LSFB_detection_coup/`)"
    L'équipe a également développé une **version V2 dédiée à l'amélioration de la détection et de l'évaluation** (271 caractéristiques avec visage + *blendshapes*, séparation stricte par signeur, 3 architectures légères et détection webcam causale par énergie cinétique). Consultez la page [**Approche V2 (`test_LSFB_detection_coup/`)**](detection_coup_v2.md).

---

## 1. Comparatif des modèles disponibles

```mermaid
flowchart LR
    IN["Squelette 3D<br/>(225 dims)"] --> B["Multi-Stream (12 flux)"]
    IN --> C["Transformer Pro"]
    IN --> D["Bi-GRU résiduel"]
    B & C & D --> E["Top-K mots"]
```

| Clé dans `predict.py` | Modèle compilé (`.keras`) | Vocabulaire | Test Top-1 / Top-3* | Caractéristiques principales |
| :--- | :--- | :---: | :---: | :--- |
| **`multistream_500`** *(défaut web)* | `lsfb_multi_500_nobottleneck.keras` | 500 mots | **54,3 % / 72,0 %** | 12 flux : 6 flux spatiaux (LSTM) + 6 flux temporels LDS (MLP) + méta-apprenant sans goulot d'étranglement |
| **`multistream_50`** | `lsfb_multistream_50_nobottleneck.keras` | 50 mots | **56,2 % / 77,1 %** | Multi-Stream bimanuel à 12 flux entraîné sur les 50 signes les plus fréquents |
| **`transformer_500`** | `lsfb_trans_500_nobottleneck.keras` | 500 mots | **51,0 % / 69,6 %** | 225 dimensions par frame, attention multi-têtes masquée et encodage positionnel |
| **`transformer_50`** *(Multi-Stream v2)* | `lsfb_trans_50_nobottleneck.keras` | 50 mots | **70,1 % / 87,6 %** | Modèle bimanuel à 12 flux sur 50 classes (meilleure précision mesurée sur 50 mots) |
| **`gru_500`** | `lsfb_gru_500_nobottleneck.keras` | 500 mots | **44,1 % / 64,4 %** | 3 couches Bi-GRU résiduelles + attention temporelle (`TemporalAttention`) |
| **`gru_50`** | `lsfb_gru_50_nobottleneck.keras` | 50 mots | **64,3 % / 82,7 %** | Version 50 mots du Bi-GRU résiduel avec attention temporelle |

*\*Précisions mesurées sans fuite de données sur les ensembles de test complets LSFB (`--max_samples 0`, séparation stratifiée 80/20 par vidéo : 3 618 vidéos de test en 50 mots et 7 924 vidéos de test en 500 mots).*

---

## 2. Représentation des données (225 dimensions par frame)

Chaque frame est représentée par un vecteur de **225 valeurs** :
- **Corps et visage (Pose)** : 33 repères $\times 3$ coordonnées $(x, y, z) = 99$ valeurs.
- **Main gauche** : 21 articulations $\times 3$ coordonnées $(x, y, z) = 63$ valeurs.
- **Main droite** : 21 articulations $\times 3$ coordonnées $(x, y, z) = 63$ valeurs.
- **Total** : $99 + 63 + 63 = \mathbf{225}$ dimensions.

### Normalisation géométrique
1. **Centrage corporel** : le point médian des épaules (le cou) est placé à l'origine $(0, 0, 0)$.
2. **Repère local des mains (pour Multi-Stream)** : chaque poignet sert d'origine locale aux 21 points de sa main afin d'isoler la configuration des doigts.
