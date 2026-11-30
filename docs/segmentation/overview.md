# Théorie et principes de la segmentation temporelle

La **segmentation temporelle en langue des signes** (*Sign Language Boundary Detection* - SLBD) consiste à localiser le début et la fin de chaque signe dans un flux vidéo continu.

Contrairement à la parole où des silences séparent parfois les mots, la langue des signes est un mouvement continu marqué par la **co-articulation** et les **transitions entre signes** (appelées *mouvements d'épenthèse*).

---

## 1. Les défis du flux continu

1. **Absence de pause systématique** : les mains enchaînent souvent plusieurs signes sans revenir au repos.
2. **Mouvements de transition (épenthèse)** : le déplacement de la main entre la fin d'un signe $S_i$ et le début du signe suivant $S_{i+1}$ ne porte aucun sens, mais produit un mouvement visible.
3. **Signes à une ou deux mains** : certains signes n'utilisent que la main dominante, tandis que d'autres mobilisent les deux mains.

---

## 2. Les 4 étapes de l'algorithme cinématique

```mermaid
graph LR
    A["Espace de signation"] --> E["Filtrage d'activité"]
    B["Énergie cinétique E(t)<br/>et Savitzky-Golay"] --> F["Profil d'énergie"]
    C["Courbure spatiale κ(t)<br/>des trajectoires"] --> G["Profil modulé"]
    D["Vallées d'épenthèse<br/>et élagage"] --> H["Segments délimités"]
    
    E & F & G --> H
```

### A. Délimitation de l'espace de signation
Les positions de repos se situent généralement le long du corps ou sur les genoux. Une zone d'activité est définie par rapport à la hauteur moyenne des épaules (`sh_y`) :

$$
y_{\text{poignet}} < y_{\text{épaule}} + \text{marge}
$$

Toute frame où les mains restent sous cette limite avec une vitesse très faible est classée comme repos.

### B. Vitesse 2D et énergie cinétique lissée
Pour chaque main, on calcule la vitesse 2D du poignet ($v_{\text{wr}}$) et du bout des doigts ($v_{\text{fg}}$), puis l'énergie cinétique combinée :

$$
E(t) = \frac{1}{2} \left( v_{\text{wr}}^2 + 0.3 \cdot v_{\text{fg}}^2 \right)
$$

Ce signal est lissé par un filtre polynomial de **Savitzky-Golay** (ordre 2, fenêtre de 9 frames) pour supprimer le bruit sans décaler les pics temporels.

### C. Modulation par la courbure spatiale $\kappa(t)$
Lorsqu'un signeur enchaîne deux signes sans s'arrêter, ses mains effectuent un **changement de direction** (point d'inflexion). L'angle de changement de direction $\kappa(t)$ module l'énergie cinétique :

$$
M(t) = \frac{E_{\text{smooth}}(t)}{1.0 + w_{\text{curv}} \cdot \kappa(t)}
$$

Cela creuse une vallée nette au moment précis où la trajectoire change de direction, ce qui facilite la détection de la frontière par `scipy.signal.find_peaks`.

### D. Élagage des transitions (*epenthesis trimming*)
Aux extrémités de chaque segment découpé, les frames de faible énergie (montée ou descente des mains) sont rognées sous un seuil proportionnel au pic du signe :

$$
\text{Seuil}_{\text{trim}} = \alpha \cdot \max_{t \in [s, e]} E_{\text{smooth}}(t)
$$

---

## 3. Hyperparamètres optimaux par défaut

| Paramètre | Rôle | Valeur optimale |
| :--- | :--- | :---: |
| `min_sign_sec` | Durée minimale d'un signe | **0.3032 s** |
| `prominence` | Proéminence requise pour valider un creux entre deux signes | **0.0616** |
| `velocity_thresh` | Seuil de vitesse séparant le repos de l'activité | **0.4784** |
| `signing_space_margin` | Marge sous les épaules définissant l'espace de signation | **0.1760** |
| `gap_max_sec` | Durée maximale d'une micro-pause comblée à l'intérieur d'un geste | **0.2941 s** |
| `valley_rel_depth` | Profondeur relative minimale d'une vallée par rapport aux pics voisins | **0.4960** |
| `min_peak_thresh` | Énergie minimale requise pour autoriser un sous-découpage | **0.2372** |
| `min_split_ratio` | Ratio de durée minimale pour tenter un sous-découpage | **1.6121** |
| `epenthesis_trim_ratio` | Ratio du pic d'énergie utilisé pour rogner les transitions | **0.2542** |
| `curvature_weight` | Poids de la courbure dans la modulation de l'énergie | **0.3956** |
