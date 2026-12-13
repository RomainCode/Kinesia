# Modèle GRU et récurrent

L'architecture **Bi-GRU résiduelle** combine 3 couches de cellules **GRU bidirectionnelles** (*Gated Recurrent Units*) avec une connexion résiduelle et un mécanisme d'**attention temporelle** (`TemporalAttention`).

Elle constitue une alternative légère, rapide à entraîner et très stable sur des vocabulaires de taille petite à moyenne (10 à 50 signes).

---

## 1. Schéma de l'architecture Bi-GRU

```mermaid
flowchart LR
    IN["Entrée<br/>(T × 225)"] --> M["Masking"]
    M --> G1["Bi-GRU 1 & 2<br/>(résiduel)"]
    G1 --> G3["Bi-GRU 3<br/>(128 dims)"]
    G3 --> ATT["Temporal<br/>Attention"]
    ATT --> OUT["Dense +<br/>Softmax"]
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
