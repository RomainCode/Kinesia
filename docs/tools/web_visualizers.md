# Visualiseurs web 2D/3D et capture

Le projet inclut plusieurs pages HTML autonomes permettant d'inspecter les coordonnées squelettiques directement dans un navigateur web.

---

## 1. Interface web temps réel (`server/`)

Le serveur Flask [`server/app.py`](../api/server.md) héberge l'interface principale de traduction temps réel ([`server/static/index.html`](file:///c:/Users/romai/Documents/LSF-prog/server/static/index.html)) :
- Exécution de MediaPipe Holistic directement dans le navigateur client.
- Envoi automatique des coordonnées géométriques 3D au serveur Flask.
- Affichage des mots reconnus en temps réel (à gauche en blanc) dans l'onglet de chat avec synthèse vocale.

```bash
python server/app.py
# Ouvrir http://127.0.0.1:5000
```

---

## 2. Visualiseur 3D interactif (`replay_3d.html`)

La page [`replay_3d.html`](file:///c:/Users/romai/Documents/LSF-prog/replay_3d.html) utilise **Three.js** pour afficher les 75 articulations dans un espace en 3 dimensions :
- Rotation, inclinaison et zoom à la souris.
- Affichage des segments osseux du torse, des bras et des doigts.
- Curseur temporel pour inspecter un signe frame par frame.

---

## 3. Visualiseur 2D sur canevas (`replay.html`)

La page [`replay.html`](file:///c:/Users/romai/Documents/LSF-prog/replay.html) propose un rendu 2D léger sur balise `<canvas>` HTML5 pour comparer rapidement les trajectoires articulaires avec la vidéo d'origine.

---

## 4. Studio d'enregistrement webcam (`web_capture.html`)

La page [`web_capture.html`](file:///c:/Users/romai/Documents/LSF-prog/web_capture.html) permet d'enregistrer une séquence de signes depuis une webcam et de télécharger les coordonnées géométriques au format JSON.
