# Modèle Multi-Stream (12 flux)

L'architecture **Multi-Stream bimanuelle** est inspirée de l'article :
> *"Sign Language Recognition Based on Hand and Body Skeletal Data"*, Dimitrios Konstantinidis, Kosmas Dimitropoulos et Petros Daras (ITI-CERTH).

Nous avons étendu le modèle original à 8 flux (une seule main) vers une **architecture bimanuelle à 12 flux** traitant simultanément le corps, la main droite et la main gauche.

---

## 1. Organisation des 12 flux

Chaque séquence est rééchantillonnée à 48 frames, puis divisée en 6 flux spatiaux (traités par des couches LSTM) et 6 flux dynamiques LDS (traités par des couches denses) :

```mermaid
flowchart TD
    IN["Séquence 48 frames (Corps + 2 mains)"] --> SP["6 flux spatiaux (LSTM)<br/>3 coordonnées + 3 Héron"]
    IN --> TP["6 flux temporels (MLP)<br/>6 descripteurs LDS"]

    SP --> VOTE["Moyenne des 12 Softmax"]
    TP --> VOTE

    SP --> META["Méta-apprenant<br/>Concat 12×128 → Dense"]
    TP --> META

    VOTE --> OUT["Fusion 50 / 50"]
    META --> OUT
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
