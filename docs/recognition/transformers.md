# Modèle Transformer Pro

L'architecture **Transformer Pro** repose sur le mécanisme d'**attention multi-têtes** (*multi-head self-attention*) appliqué aux séquences squelettiques de 225 dimensions.

Contrairement aux réseaux récurrents (LSTM ou GRU), elle met en relation simultanément toutes les frames d'un signe quelle que soit leur distance temporelle.

---

## 1. Schéma de l'architecture

```mermaid
flowchart LR
    IN["Entrée<br/>(T × 225)"] --> P["Dense 128 +<br/>PositionalEmb"]
    P --> B["3× Bloc Transformer<br/>(MHA + FFN)"]
    B --> POOL["Masked Avg<br/>Pooling"]
    POOL --> OUT["Dense +<br/>Softmax"]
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
