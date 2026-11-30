# Vue d'ensemble des architectures de reconnaissance

Le projet propose trois familles de réseaux de neurones profonds pour classifier les signes isolés à partir de leurs coordonnées squelettiques 3D. Toutes ces architectures sont entraînables via [`train.py`](training.md) et interchangeables à l'inférence dans [`predict.py`](../inference/pipeline.md).

---

## 1. Comparatif des modèles disponibles

```mermaid
graph TD
    A["Coordonnées squelettiques 3D<br/>(33 corps + 42 mains = 225 dims)"] --> B["Multi-Stream bimanuel (12 flux)<br/>Coordonnées, distances de Héron et pyramide LDS"]
    A --> C["Transformer Pro<br/>Self-attention multi-têtes masquée"]
    A --> D["Bi-GRU résiduel<br/>3 couches GRU bidirectionnelles + attention temporelle"]
    
    B & C & D --> E["Prédiction Softmax (Top-K mots)"]
```

| Clé dans `predict.py` | Modèle compilé (`.keras`) | Vocabulaire par défaut | Caractéristiques principales |
| :--- | :--- | :---: | :--- |
| **`multistream`** | `lsfb_multistream_both_hands_model.keras` | 200 mots | 12 flux : 6 flux spatiaux (LSTM) + 6 flux temporels LDS (MLP) + méta-apprenant de fusion |
| **`multistream_paper`** | `lsfb_multistream_paper_model.keras` | 50 mots | Implémentation à 8 flux (12 articulations du haut du corps + main dominante) |
| **`transformer`** | `lsfb_transformer_pro_model.keras` | 50 mots | 225 dimensions par frame, attention multi-têtes masquée et embedding positionnel |
| **`transformer_base`** | `lsfb_transformer_model.keras` | 10 mots | Version compacte du Transformer spatio-temporel |
| **`gru`** | `lsfb_gru_model.keras` | 50 mots | 3 couches Bi-GRU avec connexion résiduelle et couche d'attention temporelle (`TemporalAttention`) |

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
