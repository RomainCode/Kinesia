# Traduction LSF

Pipeline de vision par ordinateur en temps réel pour l'extraction, la normalisation spatiale et la vectorisation de squelettes 3D (haut du corps, mains, repères faciaux et expressions) dédiés à la reconnaissance de la **Langue des Signes Française (LSF)**.

---

## Fonctionnalités

* **Détection holistique asynchrone (`SkeletonDetector`) :** Utilise `MediaPipe HolisticLandmarker` en mode `LIVE_STREAM` (non bloquant) cadencé à **25 FPS** pour extraire simultanément la posture, les mains et le visage.
* **Sélection de repères pertinents pour la LSF :** Conserve uniquement le haut du corps, les 21 points par main, les contours expressifs du visage (yeux, sourcils, nez, bouche) ainsi que **16 *blendshapes*** (expressions faciales essentielles à la grammaire de la LSF).
* **Normalisation spatiale (`SkeletonNormalizer`) :** Rend les coordonnées invariantes à la position du signeur dans le cadre et à sa distance par rapport à la caméra :
  * **Translation :** Centrage de tous les points 3D autour du cou (`neck`, origine $(0, 0, 0)$).
  * **Mise à l'échelle :** Division par la distance inter-épaules ($\Vert{}\vec{P}_{\text{épaule\_G}} - \vec{P}_{\text{épaule\_D}}\Vert{}_2$).
  * **Gestion des occultations :** Les membres non détectés restent à `[0.0, 0.0, 0.0]` sans fausser la normalisation, et les *blendshapes* (déjà invariants d'échelle) sont conservés tels quels.
* **Vectorisation prête pour le Machine Learning :** Convertit chaque image traitée en un vecteur 1D `float32` de **271 caractéristiques**.

---

## Structure du vecteur de caractéristiques (271 dimensions)

La méthode `frame_to_vector()` concatène les données normalisées dans l'ordre suivant :

| Composante | Détail des points extraits | Coordonnées / Valeurs | Dimensions |
| :--- | :--- | :---: | :---: |
| **Haut du corps (`body`)** | Cou (calculé), épaules, coudes, poignets, hanches (9 points) | $9 \times (x, y, z)$ | **27** |
| **Main gauche (`left_hand`)** | 21 articulations de la main | $21 \times (x, y, z)$ | **63** |
| **Main droite (`right_hand`)** | 21 articulations de la main | $21 \times (x, y, z)$ | **63** |
| **Visage (`face`)** | Nez (5), yeux (8), sourcils (10), bouche (11) — 34 points | $34 \times (x, y, z)$ | **102** |
| **Expressions (`blendshapes`)** | Haussement/froncement sourcils, clignements, sourires, ouverture mâchoire, etc. | 16 scores $[0, 1]$ | **16** |
| **Total** | | | **271** |

---

## Installation

### 1. Prérequis
* Python 3.9 ou supérieur
* Une webcam fonctionnelle pour la capture en direct

### 2. Cloner le dépôt et installer les dépendances
```bash
git clone [https://gitlab-df.imt-atlantique.fr/r25corta/traduction-lsf.git](https://gitlab-df.imt-atlantique.fr/r25corta/traduction-lsf.git)
cd traduction-lsf
pip install opencv-python numpy mediapipe