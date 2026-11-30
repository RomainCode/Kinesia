# Serveur Flask et API REST (`server/app.py`)

Le module [`server/app.py`](file:///c:/Users/romai/Documents/LSF-prog/server/app.py) expose le pipeline **LSF-prog** sous la forme d'un serveur web et d'une API REST temps réel.

Il assure quatre fonctions :
1. **Hébergement de l'interface web** ([`server/static/index.html`](file:///c:/Users/romai/Documents/LSF-prog/server/static/index.html)) où **MediaPipe Holistic tourne côté client** dans le navigateur.
2. **Segmentation et inférence temps réel** : réception des coordonnées géométriques 3D, découpage via [`segment.py`](segment.md) et classification via [`predict.py`](predict.md).
3. **Distribution des animations d'avatar** via la route `GET /api/get_pose` connectée au dossier [`server/poses/`](file:///c:/Users/romai/Documents/LSF-prog/server/poses).
4. **Gestion des sessions par UUID et des quotas journaliers** avec régénération automatique tous les jours à minuit.

---

## 1. Architecture client ↔ serveur

```mermaid
sequenceDiagram
    participant Browser as "Navigateur client (MediaPipe Holistic Web)"
    participant Quota as "QuotaManager (UUID et quotas)"
    participant Buffer as "ClientSignBuffer (fenêtre glissante)"
    participant Seg as "segment.py (cinématique et SLBD)"
    participant Pred as "predict.py (SignPredictor Keras)"

    Browser->>Quota: 1. GET /api/init_session
    Quota-->>Browser: UUID et quota journalier

    loop Toutes les 5 frames (330 ms à 15 FPS)
        Browser->>Quota: 2. POST /api/stream_landmarks
        Quota->>Buffer: Ajout des frames au buffer
        Buffer->>Seg: compute_kinematics() + detect_sign_boundaries()
        alt Nouveau signe terminé détecté
            Seg->>Quota: Vérification du quota d'inférence
            Quota->>Pred: predict_sequences([seq_225])
            Pred-->>Browser: Mots détectés (affichés à gauche en blanc)
        else Signe en cours ou repos
            Seg-->>Browser: status listening (new_words vide)
        end
    end

    Browser->>Quota: 3. GET /api/get_pose?word=BONJOUR&uuid=...
    Quota-->>Browser: Fichier d'animation (/poses/bonjour.glb)
```

---

## 2. Démarrage du serveur

```bash
python server/app.py --host 127.0.0.1 --port 5000 --model multistream --daily_quota 1000
```

| Argument | Description | Défaut |
| :--- | :--- | :---: |
| `--host` | Adresse d'écoute du serveur Flask | `127.0.0.1` |
| `--port` | Port d'écoute | `5000` |
| `--model` | Modèle d'IA chargé par défaut (`multistream`, `transformer`, `gru`, `multistream_paper`) | `multistream` |
| `--daily_quota` | Quota journalier de crédits attribué à chaque UUID | `1000` |
| `--debug` | Active le mode debug de Flask | `False` |

---

## 3. Quotas par UUID et régénération quotidienne

Chaque client est identifié par un **UUID** transmis au choix via l'en-tête `X-Client-UUID`, le paramètre `?uuid=...`, le champ JSON `"uuid"` ou la session Flask.

### Coût par service (`SERVICE_COSTS`)

| Service | Route | Coût | Description |
| :--- | :--- | :---: | :--- |
| `init_session` | `GET /api/init_session` | **0 crédit** | Création ou récupération de l'UUID |
| `quota` | `GET /api/quota` | **0 crédit** | Consultation en lecture seule du quota restant |
| `status` | `GET /api/status` | **1 crédit** | État du serveur et liste des modèles disponibles |
| `reset` | `POST /api/reset` | **1 crédit** | Réinitialisation du buffer temporel |
| `stream_landmarks` | `POST /api/stream_landmarks` | **2 crédits** | Réception d'un lot de frames géométriques + segmentation |
| `inference_sign` | `POST /api/stream_landmarks` | **+3 crédits / signe** | Classification d'un signe isolé par le modèle de deep learning |
| `get_pose` | `GET /api/get_pose` | **5 crédits** | Téléchargement d'un fichier d'animation dans `/poses` |

Tous les quotas journaliers sont **régénérés automatiquement chaque jour à minuit** (via un thread démon en arrière-plan et une vérification à chaque requête). En cas d'épuisement du quota, l'API renvoie le code **`HTTP 429 Too Many Requests`**.

---

## 4. Référence des routes REST

### `GET /api/init_session` et `GET /api/quota`
Initialise l'UUID ou consulte l'état de sa consommation par service :
```json
{
  "uuid": "e5b848d3-cbb0-4e22-95af-bb5aac73bf12",
  "quota": {
    "daily_limit": 1000,
    "used_today": 5,
    "remaining_quota": 995,
    "last_reset_date": "2026-11-30",
    "next_auto_reset": "2026-12-01T00:00:00",
    "services_usage_today": {
      "init_session": { "calls": 1, "credits": 0 },
      "stream_landmarks": { "calls": 1, "credits": 2 },
      "inference_sign": { "calls": 1, "credits": 3 }
    }
  }
}
```

### `POST /api/stream_landmarks`
Reçoit les coordonnées géométriques extraites côté client et retourne les nouveaux mots détectés :
```json
{
  "status": "detected",
  "uuid": "e5b848d3-cbb0-4e22-95af-bb5aac73bf12",
  "model": "multistream",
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
Retourne le fichier d'animation associé au mot s'il existe dans [`server/poses/`](file:///c:/Users/romai/Documents/LSF-prog/server/poses) (`.glb`, `.gltf`, `.json`, `.fbx`, `.bvh`, `.anim`, `.npy`), ou une erreur `404` si le mot est absent.
