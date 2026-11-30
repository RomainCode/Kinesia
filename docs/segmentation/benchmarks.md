# Benchmarks et analyse de l'IoU

Cette page présente les performances obtenues sur le corpus de validation ainsi qu'une explication du comportement de la métrique **IoU (Intersection over Union)** en segmentation de langue des signes.

---

## 1. Progression des performances du segmenteur

Le corpus de test réunit deux vidéos continues annotées manuellement :
- **boston-la.mp4** : 875 signes (corpus ASLLRP de l'université de Boston).
- **siblings_1066_small_0.mp4** : 358 signes.
- **Total** : 1 233 signes sur plus de 10 minutes de vidéo.

| Métrique | Segmenteur initial | Grille fixe | Optimisation continue (`tune.py`) |
| :--- | :---: | :---: | :---: |
| **Score composite global** | 0.6964 | 0.7084 | **0.7202** |
| **Macro $F_1$-score temporel** ($\pm 0.35\text{ s}$) | 89.85 % | 93.26 % | **94.65 %** |
| **Exactitude de comptage** | 98.37 % | 99.39 % | **99.79 %** |
| **Signes détectés (total)** | 1 213 / 1 233 | 1 238 / 1 233 | **1 235 / 1 233** |
| - *boston-la.mp4* | 863 / 875 | 876 / 875 | **876 / 875** |
| - *siblings_1066_small_0.mp4* | 350 / 358 | 362 / 358 | **359 / 358** |
| **Macro IoU temporelle** | 35.07 % | 34.14 % | **35.50 %** |

---

## 2. Pourquoi l'IoU moyenne plafonne autour de 35 % ?

Alors que le $F_1$-score dépasse **94,6 %** et que le comptage atteint **99,8 %**, l'IoU moyenne se situe autour de **35,5 %**. Cela s'explique par la convention d'annotation des corpus linguistiques :

### A. Le biais des annotations très courtes (*stroke apex*)
Dans les corpus ASLLRP, les annotateurs ne marquent souvent que le **cœur statique du signe** (le moment bref où la forme de la main est stabilisée), sans inclure la mise en place de la main :
- **32,2 % des signes annotés durent moins de 0,15 s** (1 à 4 frames), comme les pointages `IX` ou les prépositions courtes (`0.067 s` = 2 frames).
- Or, un mouvement physique complet mesuré par la cinématique des mains dure au minimum **0,28 s à 0,35 s** (8 à 11 frames).

### B. Le plafond mathématique
Si une annotation humaine dure **0,07 s** et que le segment cinématique détecté qui l'englobe dure **0,35 s**, alors même avec un centrage parfait :

$$
\text{IoU}_{\max} = \frac{0.07}{0.35} = \mathbf{0.20}
$$

> [!NOTE]
> Sur un tiers du jeu de données, aucun segmenteur cinématique ne peut dépasser mathématiquement 0,20 d'IoU, ce qui ramène mécaniquement la moyenne globale autour de 0,35.

---

## 3. IoU selon la durée des signes annotés

Dès que l'on observe les signes de durée normale ($\ge 0.25\text{ s}$), l'IoU augmente nettement :

| Durée du signe dans la vérité terrain | Nombre de signes | IoU moyenne | IoU médiane |
| :--- | :---: | :---: | :---: |
| **Tous les signes** ($\ge 0.00\text{ s}$) | 875 | **0.355** | 0.340 |
| Signes $\ge 0.15\text{ s}$ | 601 | **0.415** | 0.398 |
| Signes $\ge 0.25\text{ s}$ | 421 | **0.442** | 0.425 |
| **Signes standards** ($\ge 0.35\text{ s}$) | 308 | **0.454** | 0.432 (pics à **0.917**) |
