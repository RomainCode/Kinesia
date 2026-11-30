# Prise en main rapide

Découvrez comment utiliser **LSF-prog** comme **librairie Python** (via des dictionnaires en mémoire) ou en **ligne de commande** (via des fichiers JSON).

---

## 1. Utilisation en Python (flux `dict` en mémoire)

Les modules s'enchaînent directement en mémoire sans créer de clips vidéo `.mp4` intermédiaires :

```python
import extract
import segment
import predict

# 1. Extraction : extrait le squelette 3D (T, 225) et les pistes cinématiques
coords_dict = extract.extract_coordinates("bonjour-3.mp4")

# 2. Segmentation : détecte les frontières temporelles des signes
seg_dict = segment.segment_video(coords_dict)
print(f"Signes détectés : {seg_dict['summary']['total_signs']}")

# 3. Prédiction : découpe le tenseur 3D en mémoire avec padding_frames=5
preds_dict = predict.predict_signs(
    segmentation_source=seg_dict,
    coordinates_source=coords_dict,
    model="multistream",   # Modèles disponibles : "multistream", "multistream_paper", "transformer", "gru"
    padding_frames=5,
    top_k=3
)

for p in preds_dict["predictions"]:
    best = p["top_predictions"][0]
    print(f"Signe #{p['sign_id']:02d} [{p['start_time']:.2f}s - {p['end_time']:.2f}s] -> {best['sign']} ({best['confidence_pct']}%)")
```

---

## 2. Utilisation en ligne de commande (flux `.json`)

Chaque étape peut exporter ses résultats dans un fichier `.json` réutilisable par l'étape suivante :

```bash
# 1. Extraire les coordonnées géométriques
python extract.py bonjour-3.mp4 -o bonjour_coords.json

# 2. Segmenter les signes à partir du JSON de coordonnées
python segment.py bonjour_coords.json -o bonjour_segments.json

# 3. Prédire les signes avec le modèle choisi
python predict.py bonjour_segments.json --coords bonjour_coords.json --model multistream -o preds_ms.json
python predict.py bonjour_segments.json --coords bonjour_coords.json --model transformer -o preds_tf.json
python predict.py bonjour_segments.json --coords bonjour_coords.json --model gru -o preds_gru.json
```

Pour afficher la liste des modèles disponibles :
```bash
python predict.py --list_models
```

---

## 3. Lancer le serveur web temps réel (`server/app.py`)

Pour démarrer l'interface web avec détection MediaPipe côté client et affichage des mots en direct dans le chat :

```bash
python server/app.py
```

Ouvrez ensuite [http://127.0.0.1:5000](http://127.0.0.1:5000) dans votre navigateur.

---

## 4. Consulter la documentation en local

```bash
mkdocs serve
```

Ouvrez [http://127.0.0.1:8000](http://127.0.0.1:8000) dans votre navigateur.
