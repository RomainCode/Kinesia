# Serveur Flask et API REST (`server/app.py`)

Le module [`server/app.py`](file:///c:/Users/romai/Documents/LSF-prog/server/app.py) expose le pipeline **Kinesia** sous la forme d'un serveur web et d'une API REST temps réel.

Il assure quatre fonctions :
1. **Hébergement de l'interface web** ([`server/static/index.html`](file:///c:/Users/romai/Documents/LSF-prog/server/static/index.html)) où **MediaPipe Holistic tourne côté client** dans le navigateur et où **Three.js** ([`server/static/avatar3d.js`](file:///c:/Users/romai/Documents/LSF-prog/server/static/avatar3d.js)) anime l'avatar 3D.
2. **Segmentation et inférence temps réel** : réception des coordonnées géométriques 3D, découpage via [`segment.py`](segment.md) et classification via [`predict.py`](predict.md).
3. **Distribution des modèles et animations 3D d'avatar** : tous les fichiers `.glb` du projet sont centralisés exclusivement dans `server/poses/` et servis via `GET /poses/<filename>` (alias rétrocompatible `GET /avatar/<filename>`) ainsi que `GET /api/get_pose`.
4. **Suivi statistique par UUID (sans blocage)** : enregistrement des appels journaliers et cumulés par service dans `server/quotas_db.json`.

---

## 1. Architecture client ↔ serveur

```mermaid
sequenceDiagram
    participant Web as Navigateur
    participant API as Serveur Flask
    participant IA as segment + predict

    Web->>API: GET /api/init_session
    API-->>Web: UUID + liste des 6 modèles

    loop Si mouvement détecté
        Web->>API: POST /api/stream_landmarks
        API->>IA: Segmentation + inférence
        IA-->>Web: Mots reconnus (si signe valide)
    end

    Web->>API: GET /api/get_pose?word=...
    API-->>Web: Animation 3D (.glb)
```

---

## 2. Démarrage du serveur

```bash
python server/app.py --host 127.0.0.1 --port 5000 --model multistream_500
```

| Argument | Description | Défaut |
| :--- | :--- | :---: |
| `--host` | Adresse d'écoute du serveur Flask | `127.0.0.1` |
| `--port` | Port d'écoute | `5000` |
| `--model` | Modèle d'IA chargé par défaut (`multistream_500`, `multistream_50`, `transformer_500`, `transformer_50`, `gru_500`, `gru_50`) | `multistream_500` |
| `--debug` | Active le mode debug de Flask | `False` |

---

## 3. Suivi des statistiques par UUID (sans limite)

Chaque client est identifié par un **UUID** transmis au choix via l'en-tête `X-Client-UUID`, le paramètre `?uuid=...`, le champ JSON `"uuid"` ou la session Flask.

Le gestionnaire `UsageStatsManager` enregistre les statistiques d'utilisation (appels et pondération indicative par service) **sans jamais limiter ni bloquer les requêtes**. Les compteurs journaliers (`services_usage_today`) sont remis à zéro automatiquement à minuit tandis que les cumuls globaux (`services_usage_lifetime`, `total_lifetime_calls`) sont conservés dans `server/quotas_db.json`.

### Services suivis (`SERVICE_WEIGHTS`)

| Service | Route | Pondération | Description |
| :--- | :--- | :---: | :--- |
| `init_session` | `GET /api/init_session` | `0` | Création ou récupération de l'UUID |
| `status` | `GET /api/status` | `1` | État du serveur et liste des modèles disponibles |
| `reset` | `POST /api/reset` | `1` | Réinitialisation du buffer temporel |
| `get_pose` | `GET /api/get_pose` | `2` | Téléchargement d'un fichier d'animation dans `/poses` |
| `stream_landmarks` | `POST /api/stream_landmarks` | `2` | Réception d'un lot de frames géométriques + segmentation |
| `inference_sign` | `POST /api/stream_landmarks` | `3` | Classification d'un signe isolé par le modèle de deep learning |

---

## 4. Référence des routes REST

### `GET /api/init_session` et `GET /api/stats` (alias `/api/quota`)
Initialise l'UUID ou consulte les statistiques journalières et cumulées par service :
```json
{
  "uuid": "e5b848d3-cbb0-4e22-95af-bb5aac73bf12",
  "stats": {
    "current_date": "2026-12-07",
    "calls_today": 3,
    "credits_today": 5,
    "total_lifetime_calls": 3,
    "total_lifetime_credits": 5,
    "services_usage_today": {
      "init_session": { "calls": 1, "credits": 0 },
      "stream_landmarks": { "calls": 1, "credits": 2 },
      "inference_sign": { "calls": 1, "credits": 3 }
    }
  }
}
```

### `GET /api/models` et `POST /api/select_model`
Permet à l'interface web (fenêtre **Paramètres → Modèle IA**) de lister les 6 modèles entraînés (50 à 500 mots) avec leurs précisions Top-1 / Top-3 mesurées, puis de changer dynamiquement le modèle actif pour l'UUID courant :
```json
// POST /api/select_model
{
  "uuid": "e5b848d3-cbb0-4e22-95af-bb5aac73bf12",
  "model": "gru_50"
}
```

### `POST /api/stream_landmarks`
Reçoit les coordonnées géométriques extraites côté client (uniquement lorsqu'un mouvement réel des mains est détecté par le navigateur, avec pré-tampon circulaire de 6 frames afin de ne pas couper le début du geste) et retourne les nouveaux mots détectés.

Côté serveur, la segmentation temps réel utilise `min_active_vel=0.18` ainsi qu'une validation cinématique stricte (`_is_valid_live_sign` : énergie pic `>= 0,25`, énergie moyenne `>= 0,08`, vitesse soutenue, amplitude spatiale `>= 5,5 %` et présence effective de mains MediaPipe Hands) et une garde anti-recouvrement afin d'éviter toute prédiction parasite lorsque les mains sont immobiles :
```json
{
  "status": "detected",
  "uuid": "e5b848d3-cbb0-4e22-95af-bb5aac73bf12",
  "model": "multistream_500",
  "new_words": ["BONJOUR"],
  "predictions": [
    {
      "word": "BONJOUR",
      "confidence_pct": 94.2,
      "start_time": 0.72,
      "end_time": 1.24,
      "duration": 0.52,
      "dominant_hand": "right"
    }
  ]
}
```

### `GET /api/get_pose` (ou `GET /api/get_pose/<mot>`)
Retourne le fichier d'animation associé au mot s'il existe dans [`server/poses/`](file:///c:/Users/romai/Documents/LSF-prog/server/poses) (`.glb`, `.gltf`, `.json`, `.fbx`, `.bvh`, `.anim`, `.npy`, correspondance insensible à la casse et aux accents), accompagné des en-têtes `X-Client-UUID`, `X-Pose-Filename`, `X-Calls-Today` et `X-Total-Calls`, ou une erreur `404` si le mot est absent. Lors de l'envoi d'un message dans le chat web, [`server/static/avatar3d.js`](file:///c:/Users/romai/Documents/LSF-prog/server/static/avatar3d.js) interroge automatiquement cette route pour chaque mot et joue les animations `.glb`/`.gltf` séquentiellement.

### `GET /poses/<filename>` (alias `GET /avatar/<filename>`)
Sert directement les modèles 3D `.glb` / `.gltf` centralisés exclusivement dans `server/poses/` (notamment `/poses/bonjour.glb`, chargé par défaut comme personnage 3D par `server/static/avatar3d.js`). L'alias rétrocompatible `/avatar/personnage_bonjour.glb` redirige automatiquement vers `server/poses/bonjour.glb`.

### `GET /images/<filename>`
Sert les ressources graphiques de l'interface (ex. `logo.png`) depuis `server/static/images/`, `server/images/` ou `images/`.
