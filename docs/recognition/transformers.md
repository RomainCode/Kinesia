# Modèle Transformer Pro

L'architecture **Transformer Pro** repose sur le mécanisme d'**attention multi-têtes** (*multi-head self-attention*) appliqué aux séquences squelettiques de 225 dimensions.

Contrairement aux réseaux récurrents (LSTM ou GRU), elle met en relation simultanément toutes les frames d'un signe quelle que soit leur distance temporelle.

---

## 1. Schéma de l'architecture

```mermaid
flowchart TD
    IN["Séquence squelettique (T x 225)"] --> PROJ["Projection linéaire Dense (128 dims)"]
    PROJ --> PE["PositionalEmbedding (encodage de la position temporelle)"]
    
    subgraph "Bloc Transformer (empilé N fois)"
        PE --> MHA["MultiHeadAttention (4 têtes, masque de padding)"]
        MHA --> ADD1["Connexion résiduelle + LayerNormalization"]
        ADD1 --> FFN["Réseau Feed-Forward (ReLU + Dropout 0.2)"]
        FFN --> ADD2["Connexion résiduelle + LayerNormalization"]
    end
    
    ADD2 --> POOL["MaskedAveragePooling (moyenne sur les frames non nulles)"]
    POOL --> DENSE["Dropout (0.3) + couche Dense Softmax"]
```

---

## 2. Composants clés

1. **`PositionalEmbedding`** : ajoute un vecteur appris à chaque indice temporel $t \in [0, T-1]$ pour informer le réseau de l'ordre chronologique des frames.
2. **`ComputeMask` et `MaskedAveragePooling`** : les signes ayant des durées variables, les séquences sont complétées par des zéros jusqu'à `max_frames = 100`. Le masque booléen empêche les frames de remplissage d'influencer l'attention et la moyenne finale.
3. **`WarmupCosineDecayCallback`** : fait croître linéairement le taux d'apprentissage pendant les 5 premières époques (*warmup*), puis le réduit progressivement selon une courbe cosinus.

---

## 3. Entraîner ce modèle avec `train.py`

```bash
python train.py \
    --model transformer \
    --top_n 50 \
    --augment_factor 2 \
    --num_blocks 3 \
    --epochs 45 \
    --batch_size 32
```
