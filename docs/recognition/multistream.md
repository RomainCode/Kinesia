# Modèle Multi-Stream (12 flux)

L'architecture **Multi-Stream bimanuelle** est inspirée de l'article :
> *"Sign Language Recognition Based on Hand and Body Skeletal Data"*, Dimitrios Konstantinidis, Kosmas Dimitropoulos et Petros Daras (ITI-CERTH).

Nous avons étendu le modèle original à 8 flux (une seule main) vers une **architecture bimanuelle à 12 flux** traitant simultanément le corps, la main droite et la main gauche.

---

## 1. Organisation des 12 flux

Chaque séquence est rééchantillonnée à 48 frames, puis divisée en 6 flux spatiaux (traités par des couches LSTM) et 6 flux dynamiques LDS (traités par des couches denses) :

```mermaid
flowchart TD
    subgraph "Flux spatiaux (séquences de 48 frames -> LSTM)"
        S1["Flux 1 : coordonnées du corps"]
        S2["Flux 2 : coordonnées main droite"]
        S3["Flux 3 : coordonnées main gauche"]
        S4["Flux 4 : distances de Héron corps"]
        S5["Flux 5 : distances de Héron main droite"]
        S6["Flux 6 : distances de Héron main gauche"]
    end

    subgraph "Flux temporels (descripteurs LDS -> MLP)"
        T1["Flux 7 : LDS coordonnées corps"]
        T2["Flux 8 : LDS coordonnées main droite"]
        T3["Flux 9 : LDS coordonnées main gauche"]
        T4["Flux 10 : LDS distances corps"]
        T5["Flux 11 : LDS distances main droite"]
        T6["Flux 12 : LDS distances main gauche"]
    end

    S1 & S2 & S3 & S4 & S5 & S6 --> M1["Moyenne des 12 sorties Softmax"]
    T1 & T2 & T3 & T4 & T5 & T6 --> M1
    
    S1 & S2 & S3 & S4 & S5 & S6 --> META["Méta-apprenant (concaténation 12x128 -> Dense)"]
    T1 & T2 & T3 & T4 & T5 & T6 --> META
    
    M1 & META --> FUSION["Prédiction finale fusionnée"]
```

---

## 2. Distances articulations-droites (formule de Héron)

En complément des coordonnées $(x, y, z)$, les flux 4, 5 et 6 calculent la distance orthogonale de chaque articulation $J_1$ à une série de segments osseux de référence $(J_2, J_3)$ grâce à la **formule de Héron** :

$$
s = \frac{d(J_1, J_2) + d(J_2, J_3) + d(J_3, J_1)}{2}
$$

$$
\text{Aire}(J_1, J_2, J_3) = \sqrt{s(s - d(J_1, J_2))(s - d(J_2, J_3))(s - d(J_3, J_1))}
$$

$$
d(J_1, J_2 \to J_3) = \frac{2 \times \text{Aire}(J_1, J_2, J_3)}{d(J_2, J_3)}
$$

Ces distances sont invariantes par translation et rotation globale.

---

## 3. Descripteurs dynamiques LDS sur pyramide temporelle

Les flux 7 à 12 résument la dynamique de chaque séquence sur une pyramide temporelle à 7 sous-segments (séquence complète, 2 moitiés, 4 quarts) à l'aide des statistiques de vitesse et d'une décomposition en valeurs singulières (SVD) normalisée en norme $L_2$.

---

## 4. Fusion par vote et méta-apprenant

1. **Vote direct des 12 flux** : chaque flux produit un vecteur de probabilités $P_i$, dont on calcule la moyenne $P_{\text{flux}} = \frac{1}{12} \sum_{i=1}^{12} P_i$.
2. **Méta-apprenant** : les 12 vecteurs latents de dimension 128 sont concaténés ($12 \times 128 = 1536$) et passent dans une couche dense produisant $P_{\text{meta}}$.
3. **Prédiction finale** :

$$
P_{\text{final}} = 0.5 \cdot P_{\text{flux}} + 0.5 \cdot P_{\text{meta}}
$$

---

## 5. Entraîner ce modèle avec `train.py`

```bash
python train.py \
    --model multistream \
    --top_n 200 \
    --max_samples 0 \
    --augment_factor 2 \
    --epochs 60 \
    --batch_size 32
```
