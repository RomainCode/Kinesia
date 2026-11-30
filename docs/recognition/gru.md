# Modèle GRU et récurrent

L'architecture **Bi-GRU résiduelle** combine 3 couches de cellules **GRU bidirectionnelles** (*Gated Recurrent Units*) avec une connexion résiduelle et un mécanisme d'**attention temporelle** (`TemporalAttention`).

Elle constitue une alternative légère, rapide à entraîner et très stable sur des vocabulaires de taille petite à moyenne (10 à 50 signes).

---

## 1. Schéma de l'architecture Bi-GRU

```mermaid
flowchart TD
    IN["Séquence squelettique (T x 225)"] --> MASK["Couche Masking (ignore les frames nulles 0.0)"]
    MASK --> GRU1["Bidirectional GRU 1 (128 unités -> 256 dims) + LayerNorm"]
    
    GRU1 --> GRU2["Bidirectional GRU 2 (128 unités -> 256 dims) + LayerNorm"]
    GRU2 --> RES["Connexion résiduelle (Add GRU1 + GRU2)"]
    
    RES --> GRU3["Bidirectional GRU 3 (64 unités -> 128 dims) + LayerNorm"]
    GRU3 --> ATT["TemporalAttention (pondération apprise des instants clés)"]
    
    ATT --> MLP["Tête de classification Dense (256 -> 128) + Softmax"]
```

---

## 2. Points forts de l'architecture

1. **Lecture bidirectionnelle** : chaque couche parcourt le signe du début vers la fin et de la fin vers le début.
2. **Connexion résiduelle** : l'addition directe entre la sortie de la première et de la deuxième couche Bi-GRU facilite la propagation du gradient.
3. **Attention temporelle (`TemporalAttention`)** : au lieu de ne retenir que la dernière frame de la séquence, le réseau apprend à pondérer les frames les plus discriminantes au cœur du geste.

---

## 3. Entraîner ce modèle avec `train.py`

```bash
python train.py \
    --model gru \
    --top_n 50 \
    --augment_factor 2 \
    --epochs 45 \
    --batch_size 32
```
