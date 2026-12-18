"""
app.py - Serveur Flask Temps Réel pour la Reconnaissance de la Langue des Signes (Kinesia).

Caractéristiques :
- Sert l'interface Web (HTML/CSS/JS) où MediaPipe Holistic tourne côté client (navigateur).
- Gestion des sessions par UUID (`/api/init_session`) avec enregistrement des statistiques
  d'utilisation par service (journalier et cumulé, sans aucune limitation ni blocage).
- Reçoit en temps réel les coordonnées géométriques 3D extraites côté client (`/api/stream_landmarks`).
- Segmente à la volée les gestes via `segment.py` et prédit les signes via `predict.py`
  (avec support des modèles d'IA interchangeables : multistream, transformer, gru).
- Retourne instantanément les mots détectés au site pour les afficher à gauche en blanc dans l'onglet Chat.
- Route `GET /api/get_pose` récupérant le fichier d'animation d'avatar associé à un mot dans `/poses`.

LANCEMENT :
    python server/app.py
    # Puis ouvrir http://127.0.0.1:5000 dans le navigateur.
"""

import os
import sys
import uuid
import time
import json
import argparse
import threading
import unicodedata
from datetime import date, datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, session

# Ajout de la racine du projet au PYTHONPATH pour importer extract, segment, predict
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Positionne le répertoire de travail à la racine pour la résolution des chemins de modèles (test_LSFB/...)
os.chdir(ROOT_DIR)

import segment
import predict

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(SERVER_DIR, "static")
IMAGES_DIR = os.path.join(SERVER_DIR, "images")
POSES_DIR = os.path.join(SERVER_DIR, "poses")
QUOTAS_FILE = os.path.join(SERVER_DIR, "quotas_db.json")
os.makedirs(POSES_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")
app.secret_key = "kinesia_realtime_secret_key"


# =====================================================================
# 1. ENREGISTREMENT DES STATISTIQUES D'UTILISATION PAR UUID (SANS LIMITE)
# =====================================================================

# Pondération indicative enregistrée dans les statistiques par service (aucun blocage)
SERVICE_WEIGHTS: Dict[str, int] = {
    "init_session": 0,      # Initialisation / récupération de l'UUID
    "status": 1,            # Consultation de l'état et des modèles (/api/status)
    "reset": 1,             # Réinitialisation du buffer (/api/reset)
    "get_pose": 2,          # Téléchargement d'une animation d'avatar (/api/get_pose)
    "stream_landmarks": 2,  # Flux géométrique temps réel + segmentation (/api/stream_landmarks)
    "inference_sign": 3,    # Inférence d'un signe isolé par le modèle Deep Learning
}


class UsageStatsManager:
    """
    Enregistre les statistiques d'utilisation par service pour chaque UUID client
    (compteurs journaliers remis à zéro chaque jour + cumuls totaux), sans aucune
    limite ni blocage de requête. Persiste les statistiques dans `server/quotas_db.json`.
    """

    def __init__(self, storage_path: str = QUOTAS_FILE):
        self.storage_path = storage_path
        self.lock = threading.Lock()
        self.users: Dict[str, Dict[str, Any]] = {}
        self._load()
        self._start_daily_rollover_daemon()

    @staticmethod
    def _today_str() -> str:
        return date.today().isoformat()

    def _load(self):
        if os.path.isfile(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "users" in data:
                    self.users = data["users"]
            except Exception:
                self.users = {}

    def _save(self):
        try:
            payload = {
                "updated_at": datetime.now().isoformat(),
                "users": self.users,
            }
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _create_or_refresh_record(self, user_uuid: str) -> Dict[str, Any]:
        today = self._today_str()
        rec = self.users.get(user_uuid)

        if rec is None:
            rec = {
                "uuid": user_uuid,
                "created_at": datetime.now().isoformat(),
                "last_activity_at": datetime.now().isoformat(),
                "current_date": today,
                "calls_today": 0,
                "credits_today": 0,
                "services_usage_today": {k: {"calls": 0, "credits": 0} for k in SERVICE_WEIGHTS},
                "services_usage_lifetime": {k: {"calls": 0, "credits": 0} for k in SERVICE_WEIGHTS},
                "total_lifetime_calls": 0,
                "total_lifetime_credits": 0,
            }
            self.users[user_uuid] = rec
            self._save()
            return rec

        # Migration douce des anciens enregistrements (suppression des champs limitants)
        rec.pop("daily_limit", None)
        rec.pop("remaining_quota", None)
        if "used_today" in rec and "credits_today" not in rec:
            rec["credits_today"] = rec.pop("used_today")
        else:
            rec.pop("used_today", None)
        if "last_reset_date" in rec and "current_date" not in rec:
            rec["current_date"] = rec.pop("last_reset_date")
        else:
            rec.pop("last_reset_date", None)
        rec.setdefault("calls_today", sum(v.get("calls", 0) for v in rec.get("services_usage_today", {}).values()))
        rec.setdefault("credits_today", 0)
        rec.setdefault("services_usage_today", {k: {"calls": 0, "credits": 0} for k in SERVICE_WEIGHTS})
        rec.setdefault("services_usage_lifetime", {k: {"calls": 0, "credits": 0} for k in SERVICE_WEIGHTS})
        rec.setdefault("total_lifetime_calls", 0)
        rec.setdefault("total_lifetime_credits", 0)

        # Remise à zéro des compteurs journaliers lors du changement de jour
        if rec.get("current_date") != today:
            rec["current_date"] = today
            rec["calls_today"] = 0
            rec["credits_today"] = 0
            rec["services_usage_today"] = {k: {"calls": 0, "credits": 0} for k in SERVICE_WEIGHTS}
            self._save()

        return rec

    def rollover_all_if_new_day(self) -> int:
        """Réinitialise les compteurs journaliers de statistiques lors d'un changement de date."""
        today = self._today_str()
        updated = 0
        with self.lock:
            for rec in self.users.values():
                if rec.get("current_date", rec.get("last_reset_date")) != today:
                    rec.pop("daily_limit", None)
                    rec.pop("remaining_quota", None)
                    rec.pop("used_today", None)
                    rec.pop("last_reset_date", None)
                    rec["current_date"] = today
                    rec["calls_today"] = 0
                    rec["credits_today"] = 0
                    rec["services_usage_today"] = {k: {"calls": 0, "credits": 0} for k in SERVICE_WEIGHTS}
                    updated += 1
            if updated > 0:
                self._save()
        return updated

    def _start_daily_rollover_daemon(self):
        """Thread démon léger pour réinitialiser les compteurs journaliers à minuit."""
        def _worker():
            while True:
                time.sleep(60)
                self.rollover_all_if_new_day()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def get_stats(self, user_uuid: str) -> Dict[str, Any]:
        with self.lock:
            rec = self._create_or_refresh_record(user_uuid)
            return {
                "uuid": rec["uuid"],
                "current_date": rec["current_date"],
                "last_activity_at": rec.get("last_activity_at"),
                "calls_today": rec["calls_today"],
                "credits_today": rec["credits_today"],
                "services_usage_today": rec["services_usage_today"],
                "services_usage_lifetime": rec["services_usage_lifetime"],
                "total_lifetime_calls": rec["total_lifetime_calls"],
                "total_lifetime_credits": rec["total_lifetime_credits"],
            }

    def record(
        self,
        user_uuid: str,
        service_name: str,
        extra_credits: int = 0
    ) -> Dict[str, Any]:
        """
        Enregistre un appel à `service_name` pour `user_uuid` sans jamais bloquer la requête.
        Retourne le dictionnaire de statistiques mis à jour.
        """
        weight = max(0, SERVICE_WEIGHTS.get(service_name, 1) + extra_credits)

        with self.lock:
            rec = self._create_or_refresh_record(user_uuid)
            rec["last_activity_at"] = datetime.now().isoformat()
            rec["calls_today"] += 1
            rec["credits_today"] += weight
            rec["total_lifetime_calls"] += 1
            rec["total_lifetime_credits"] += weight

            for bucket_key in ("services_usage_today", "services_usage_lifetime"):
                bucket = rec[bucket_key]
                if service_name not in bucket:
                    bucket[service_name] = {"calls": 0, "credits": 0}
                bucket[service_name]["calls"] += 1
                bucket[service_name]["credits"] += weight

            self._save()

            return {
                "uuid": rec["uuid"],
                "current_date": rec["current_date"],
                "last_activity_at": rec["last_activity_at"],
                "last_service_called": service_name,
                "calls_today": rec["calls_today"],
                "credits_today": rec["credits_today"],
                "services_usage_today": rec["services_usage_today"],
                "total_lifetime_calls": rec["total_lifetime_calls"],
                "total_lifetime_credits": rec["total_lifetime_credits"],
            }


STATS_MANAGER = UsageStatsManager()


def resolve_request_uuid(payload: Optional[Dict[str, Any]] = None) -> str:
    """
    Résout l'UUID de l'utilisateur à partir de :
    1. Header HTTP `X-Client-UUID`
    2. Paramètre GET `uuid` ou `client_id`
    3. Corps JSON `uuid` ou `client_id`
    4. Session Flask `session['uuid']` (créée automatiquement si absente)
    """
    header_uuid = request.headers.get("X-Client-UUID", "").strip()
    if header_uuid:
        session["uuid"] = header_uuid
        return header_uuid

    arg_uuid = (request.args.get("uuid") or request.args.get("client_id") or "").strip()
    if arg_uuid:
        session["uuid"] = arg_uuid
        return arg_uuid

    if payload and isinstance(payload, dict):
        body_uuid = str(payload.get("uuid") or payload.get("client_id") or "").strip()
        if body_uuid:
            session["uuid"] = body_uuid
            return body_uuid

    if "uuid" not in session or not session["uuid"]:
        session["uuid"] = str(uuid.uuid4())
    return str(session["uuid"])


# =====================================================================
# 2. GESTIONNAIRE DE MODÈLES D'IA & BUFFERS TEMPS RÉEL PAR SESSION
# =====================================================================

PREDICTORS_CACHE: Dict[str, predict.SignPredictor] = {}
CLIENT_SELECTED_MODELS: Dict[str, str] = {}
DEFAULT_MODEL_KEY = "multistream_500"


def get_predictor(model_key: str = DEFAULT_MODEL_KEY) -> predict.SignPredictor:
    """Charge et met en cache le prédicteur Keras demandé."""
    raw_key = model_key or DEFAULT_MODEL_KEY
    lower_key = raw_key.lower()
    if lower_key in predict.MODEL_ALIASES:
        key = predict.MODEL_ALIASES[lower_key]
    elif lower_key in predict.MODEL_REGISTRY:
        key = lower_key
    else:
        key = raw_key
    if key not in PREDICTORS_CACHE:
        print(f"[Serveur LSF] Chargement du modèle d'IA '{key}' en mémoire...")
        PREDICTORS_CACHE[key] = predict.SignPredictor(model=key)
        print(f"[Serveur LSF] Modèle '{key}' prêt ({len(PREDICTORS_CACHE[key].classes)} classes).")
    return PREDICTORS_CACHE[key]


def list_web_models() -> List[Dict[str, Any]]:
    """Retourne la liste ordonnée des 6 modèles entraînés (50 à 500 mots) sélectionnables dans l'interface web."""
    all_models = predict.list_available_models()
    selectable: List[Dict[str, Any]] = []
    for key, info in all_models.items():
        if info.get("web_selectable"):
            selectable.append({
                "model_key": key,
                "label": info["label"],
                "family": info["family"],
                "num_classes": info["num_classes"],
                "top1_pct": info.get("top1_pct"),
                "top3_pct": info.get("top3_pct"),
                "description": info["description"],
                "available": info["available"],
                "loaded": key in PREDICTORS_CACHE,
            })
    return selectable


class ClientSignBuffer:
    """
    Buffer glissant par client stockant les frames géométriques reçues depuis MediaPipe Web
    et détectant automatiquement la fin d'un signe (ou d'une phrase) pour envoyer les mots au Chat.
    """

    def __init__(self, fps: float = 15.0):
        self.fps = fps
        self.reset()

    def reset(self):
        self.wrist_R: List[Optional[List[float]]] = []
        self.wrist_L: List[Optional[List[float]]] = []
        self.fingers_R: List[Optional[List[float]]] = []
        self.fingers_L: List[Optional[List[float]]] = []
        self.shoulders_y: List[float] = []
        self.is_blank: List[bool] = []
        self.features_225: List[np.ndarray] = []
        self.emitted_end_frame: int = 0
        self.last_update_ts: float = time.time()

    def append_frames(self, frames: List[Dict[str, Any]], fps: Optional[float] = None):
        if fps and fps > 0:
            self.fps = float(fps)
        self.last_update_ts = time.time()

        for f in frames:
            f225 = f.get("features_225")
            if f225 is not None and len(f225) == 225:
                vec = np.asarray(f225, dtype=np.float32)
            else:
                vec = self._build_225_from_raw(f)

            self.features_225.append(vec)
            self.wrist_R.append(f.get("wrist_R"))
            self.wrist_L.append(f.get("wrist_L"))
            self.fingers_R.append(f.get("fingers_R"))
            self.fingers_L.append(f.get("fingers_L"))
            self.shoulders_y.append(float(f.get("sh_y", 0.5)))
            self.is_blank.append(bool(f.get("is_blank", False)))

        # Garde une fenêtre glissante raisonnable (max ~450 frames = 30s à 15 FPS)
        max_buffer = 450
        if len(self.features_225) > max_buffer:
            trim = len(self.features_225) - max_buffer
            self.wrist_R = self.wrist_R[trim:]
            self.wrist_L = self.wrist_L[trim:]
            self.fingers_R = self.fingers_R[trim:]
            self.fingers_L = self.fingers_L[trim:]
            self.shoulders_y = self.shoulders_y[trim:]
            self.is_blank = self.is_blank[trim:]
            self.features_225 = self.features_225[trim:]
            self.emitted_end_frame = max(0, self.emitted_end_frame - trim)

    @staticmethod
    def _build_225_from_raw(f: Dict[str, Any]) -> np.ndarray:
        """Construit le vecteur normalisé de 225 dimensions si le client envoie pose/lh/rh séparément."""
        pose = np.asarray(f.get("pose", np.zeros((33, 3))), dtype=np.float32).reshape(33, 3)
        lh = np.asarray(f.get("left_hand", np.zeros((21, 3))), dtype=np.float32).reshape(21, 3)
        rh = np.asarray(f.get("right_hand", np.zeros((21, 3))), dtype=np.float32).reshape(21, 3)

        if np.any(pose != 0):
            neck = 0.5 * (pose[11:12, :] + pose[12:13, :])
            pose_n = pose - neck
            lh_n = (lh - neck) if np.any(lh != 0) else lh
            rh_n = (rh - neck) if np.any(rh != 0) else rh
        else:
            pose_n, lh_n, rh_n = pose, lh, rh

        return np.concatenate([pose_n.flatten(), lh_n.flatten(), rh_n.flatten()]).astype(np.float32)

    def to_coords_dict(self) -> Dict[str, Any]:
        total_f = len(self.features_225)
        dur = round(float(total_f / max(1.0, self.fps)), 3)
        f225_arr = np.array(self.features_225, dtype=np.float32) if total_f > 0 else np.zeros((0, 225), dtype=np.float32)
        return {
            "video_info": {
                "file_name": "client_webcam_stream",
                "file_path": "client_webcam_stream",
                "fps": self.fps,
                "total_frames": total_f,
                "duration_sec": dur,
                "resolution": {"width": 640, "height": 480},
            },
            "kinematic_tracks": {
                "wrist_R": self.wrist_R,
                "wrist_L": self.wrist_L,
                "fingers_R": self.fingers_R,
                "fingers_L": self.fingers_L,
                "shoulders_y": self.shoulders_y,
                "is_blank": self.is_blank,
            },
            "features_225": f225_arr,
        }


CLIENT_BUFFERS: Dict[str, ClientSignBuffer] = {}


def get_client_buffer(client_id: str, fps: float = 15.0) -> ClientSignBuffer:
    if client_id not in CLIENT_BUFFERS:
        CLIENT_BUFFERS[client_id] = ClientSignBuffer(fps=fps)
    return CLIENT_BUFFERS[client_id]


# =====================================================================
# 3. ROUTES D'AUTHENTIFICATION UUID, QUOTAS & STATUT
# =====================================================================

@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/images/<path:filename>")
def serve_images(filename: str):
    """Sert les images depuis `server/static/images/`, `server/images/` ou `images/`."""
    for img_dir in (os.path.join(STATIC_DIR, "images"), IMAGES_DIR, os.path.join(ROOT_DIR, "images")):
        full_path = os.path.join(img_dir, filename)
        if os.path.isfile(full_path):
            return send_from_directory(img_dir, filename)
    return jsonify({"error": f"Image introuvable : {filename}"}), 404


@app.route("/poses/<path:filename>")
@app.route("/avatar/<path:filename>")
def serve_poses(filename: str):
    """Sert les modèles 3D (.glb/.gltf) centralisés dans `server/poses/` (avec alias rétrocompatible /avatar/)."""
    safe_name = os.path.basename(filename)
    full_path = os.path.join(POSES_DIR, safe_name)
    if os.path.isfile(full_path):
        return send_from_directory(POSES_DIR, safe_name)

    # Alias rétrocompatibles pour l'avatar par défaut (bonjour.glb / personnage_bonjour.glb -> garcon_bonjour.glb ou 1er .glb)
    if safe_name.lower() in ("personnage_bonjour.glb", "bonjour.glb", "default.glb"):
        for fallback_name in ("garcon_bonjour.glb", "bonjour.glb"):
            if os.path.isfile(os.path.join(POSES_DIR, fallback_name)):
                return send_from_directory(POSES_DIR, fallback_name)
        glb_candidates = sorted(
            f for f in os.listdir(POSES_DIR)
            if os.path.isfile(os.path.join(POSES_DIR, f)) and f.lower().endswith((".glb", ".gltf"))
        )
        if glb_candidates:
            return send_from_directory(POSES_DIR, glb_candidates[0])

    return jsonify({"error": f"Modèle 3D introuvable dans server/poses/ : {safe_name}"}), 404


@app.route("/api/init_session", methods=["GET", "POST"])
def api_init_session():
    """
    Initialise ou récupère l'UUID de l'utilisateur et retourne ses statistiques d'utilisation
    ainsi que le modèle d'IA actuellement sélectionné pour sa session.
    """
    payload = request.get_json(silent=True) or {}
    user_uuid = resolve_request_uuid(payload)
    stats_info = STATS_MANAGER.record(user_uuid, "init_session")
    selected_model = CLIENT_SELECTED_MODELS.get(user_uuid, DEFAULT_MODEL_KEY)
    return jsonify({
        "uuid": user_uuid,
        "selected_model": selected_model,
        "default_model": DEFAULT_MODEL_KEY,
        "models": list_web_models(),
        "stats": stats_info,
    })


@app.route("/api/models", methods=["GET"])
def api_models():
    """Retourne les 6 modèles entraînés (50 à 500 mots) sélectionnables dans l'onglet Paramètres."""
    user_uuid = resolve_request_uuid()
    selected_model = CLIENT_SELECTED_MODELS.get(user_uuid, DEFAULT_MODEL_KEY)
    return jsonify({
        "uuid": user_uuid,
        "selected_model": selected_model,
        "default_model": DEFAULT_MODEL_KEY,
        "models": list_web_models(),
    })


@app.route("/api/select_model", methods=["POST"])
def api_select_model():
    """Sélectionne et pré-charge en mémoire l'un des modèles entraînés pour la session UUID courante."""
    payload = request.get_json(silent=True) or {}
    user_uuid = resolve_request_uuid(payload)
    requested = str(payload.get("model") or "").strip()
    if not requested:
        return jsonify({"error": "Paramètre 'model' manquant."}), 400

    lower_req = requested.lower()
    resolved_key = predict.MODEL_ALIASES.get(lower_req, lower_req)
    if resolved_key not in predict.MODEL_REGISTRY:
        return jsonify({
            "error": f"Modèle inconnu : '{requested}'.",
            "available_keys": [m["model_key"] for m in list_web_models()],
        }), 400

    try:
        predictor = get_predictor(resolved_key)
    except Exception as exc:
        return jsonify({"error": f"Impossible de charger le modèle '{resolved_key}' : {exc}"}), 500

    CLIENT_SELECTED_MODELS[user_uuid] = resolved_key
    if user_uuid in CLIENT_BUFFERS:
        CLIENT_BUFFERS[user_uuid].reset()

    spec = predict.MODEL_REGISTRY[resolved_key]
    return jsonify({
        "status": "ok",
        "uuid": user_uuid,
        "selected_model": resolved_key,
        "label": spec.get("label", resolved_key),
        "num_classes": len(predictor.classes),
        "description": spec.get("description", ""),
        "models": list_web_models(),
    })


@app.route("/api/stats", methods=["GET"])
@app.route("/api/quota", methods=["GET"])
def api_stats():
    """
    Consulte les statistiques d'utilisation (journalier et cumulé par service) d'un UUID.
    """
    user_uuid = resolve_request_uuid()
    stats_info = STATS_MANAGER.get_stats(user_uuid)
    return jsonify({
        "uuid": user_uuid,
        "stats": stats_info,
    })


@app.route("/api/status", methods=["GET"])
def api_status():
    """Retourne l'état du serveur et la liste des modèles d'IA disponibles."""
    user_uuid = resolve_request_uuid()
    stats_info = STATS_MANAGER.record(user_uuid, "status")

    models_info = predict.list_available_models()
    return jsonify({
        "status": "ok",
        "uuid": user_uuid,
        "default_model": DEFAULT_MODEL_KEY,
        "loaded_models": list(PREDICTORS_CACHE.keys()),
        "available_models": models_info,
        "stats": stats_info,
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Réinitialise le buffer géométrique du client."""
    data = request.get_json(silent=True) or {}
    user_uuid = resolve_request_uuid(data)
    stats_info = STATS_MANAGER.record(user_uuid, "reset")

    if user_uuid in CLIENT_BUFFERS:
        CLIENT_BUFFERS[user_uuid].reset()
    return jsonify({
        "status": "reset",
        "uuid": user_uuid,
        "stats": stats_info,
    })


@app.route("/api/get_pose", methods=["GET"])
@app.route("/api/get_pose/<path:word_param>", methods=["GET"])
def api_get_pose(word_param: Optional[str] = None):
    """
    Récupère le fichier d'animation pour l'avatar correspondant au mot demandé
    s'il existe dans le répertoire `/poses` et enregistre l'appel dans les statistiques.
    Accepte :
      - GET /api/get_pose?word=BONJOUR&uuid=<uuid>
      - GET /api/get_pose/BONJOUR
    """
    user_uuid = resolve_request_uuid()
    stats_info = STATS_MANAGER.record(user_uuid, "get_pose")

    word = (
        word_param
        or request.args.get("word")
        or request.args.get("mot")
        or request.args.get("sign")
        or request.args.get("pose")
        or ""
    ).strip()

    if not word:
        return jsonify({"error": "Paramètre 'word' (ou 'mot') manquant.", "stats": stats_info}), 400

    def _strip_accents(text: str) -> str:
        return "".join(
            ch for ch in unicodedata.normalize("NFKD", text)
            if not unicodedata.combining(ch)
        ).lower()

    safe_word = os.path.basename(word)
    word_stem, word_ext = os.path.splitext(safe_word)
    target_lower = safe_word.lower()
    stem_lower = word_stem.lower()
    stem_norm = _strip_accents(word_stem)

    candidate_dirs = [POSES_DIR]

    preferred_exts = [".glb", ".gltf", ".json", ".fbx", ".bvh", ".anim", ".npy"]

    def _send_with_stats_headers(directory: str, filename: str):
        resp = send_from_directory(directory, filename)
        resp.headers["X-Client-UUID"] = user_uuid
        resp.headers["X-Calls-Today"] = str(stats_info["calls_today"])
        resp.headers["X-Total-Calls"] = str(stats_info["total_lifetime_calls"])
        resp.headers["X-Pose-Filename"] = filename
        return resp

    for p_dir in candidate_dirs:
        if not os.path.isdir(p_dir):
            continue

        files = [f for f in os.listdir(p_dir) if os.path.isfile(os.path.join(p_dir, f))]

        if word_ext:
            for fname in files:
                if fname.lower() == target_lower:
                    return _send_with_stats_headers(p_dir, fname)

        for ext in preferred_exts:
            for fname in files:
                if fname.lower() == f"{stem_lower}{ext}":
                    return _send_with_stats_headers(p_dir, fname)

        for fname in files:
            f_stem, _ = os.path.splitext(fname)
            if f_stem.lower() == stem_lower:
                return _send_with_stats_headers(p_dir, fname)

        # Correspondance tolérante aux accents (ex: "désolé" -> "desole.glb")
        for ext in preferred_exts:
            for fname in files:
                f_stem, f_ext = os.path.splitext(fname)
                if f_ext.lower() == ext and _strip_accents(f_stem) == stem_norm:
                    return _send_with_stats_headers(p_dir, fname)

        for fname in files:
            f_stem, _ = os.path.splitext(fname)
            if _strip_accents(f_stem) == stem_norm:
                return _send_with_stats_headers(p_dir, fname)

        # Correspondance sur nom préfixé (ex: "bonjour" -> "garcon_bonjour.glb" ou "personnage_bonjour.glb")
        for ext in preferred_exts:
            for fname in files:
                f_stem, f_ext = os.path.splitext(fname)
                if f_ext.lower() != ext:
                    continue
                tokens = [t for t in _strip_accents(f_stem).replace("-", "_").split("_") if t]
                if stem_norm and (tokens[-1:] == [stem_norm] or stem_norm in tokens):
                    return _send_with_stats_headers(p_dir, fname)

    return jsonify({
        "error": f"Aucun fichier d'animation trouvé pour le mot '{safe_word}' dans /poses.",
        "word": safe_word,
        "found": False,
        "stats": stats_info,
    }), 404


# =====================================================================
# 4. ROUTE TEMPS RÉEL : RÉCEPTION DES DONNÉES GÉOMÉTRIQUES & DÉTECTION
# =====================================================================

@app.route("/api/stream_landmarks", methods=["POST"])
def api_stream_landmarks():
    """
    Reçoit un lot de frames géométriques extraites côté client par MediaPipe Holistic Web.
    Enregistre les statistiques d'utilisation ('stream_landmarks' et 'inference_sign').
    """
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Payload JSON manquant"}), 400

    user_uuid = resolve_request_uuid(payload)
    stats_info = STATS_MANAGER.record(user_uuid, "stream_landmarks")

    fps = float(payload.get("fps", 15.0))
    model_key = str(payload.get("model") or CLIENT_SELECTED_MODELS.get(user_uuid) or DEFAULT_MODEL_KEY)
    flush = bool(payload.get("flush", False))
    frames = payload.get("frames", [])

    buf = get_client_buffer(user_uuid, fps=fps)
    if frames:
        buf.append_frames(frames, fps=fps)

    total_frames = len(buf.features_225)
    min_frames_needed = max(5, int(0.30 * buf.fps))

    if total_frames < min_frames_needed:
        if flush:
            buf.reset()
        return jsonify({
            "status": "buffering",
            "uuid": user_uuid,
            "buffered_frames": len(buf.features_225),
            "new_words": [],
            "predictions": [],
            "stats": stats_info,
        })

    coords_dict = buf.to_coords_dict()
    f225_matrix = coords_dict["features_225"]
    kinematics = segment.compute_kinematics(coords_dict)
    params = segment.load_segmentation_parameters(None)
    # En flux webcam temps réel, une main immobile dans le cadre ne doit pas ouvrir un bloc actif
    seg_raw = segment.detect_sign_boundaries(kinematics, min_active_vel=0.18, **params)
    all_signs = seg_raw["sign_segments"]

    v_max_smooth = np.maximum(kinematics["v_R_smooth"], kinematics["v_L_smooth"])
    E_smooth = kinematics["E_smooth"]
    wr_R_2d = kinematics["wr_R_2d"]
    wr_L_2d = kinematics["wr_L_2d"]
    is_valid_R = kinematics["is_valid_R"]
    is_valid_L = kinematics["is_valid_L"]

    def _is_valid_live_sign(start_f: int, end_f: int) -> bool:
        """Vérifie qu'un segment correspond à un vrai mouvement de main (et non au bruit webcam/mains immobiles)."""
        seg_len = end_f - start_f
        if seg_len < min_frames_needed:
            return False

        seg_e = E_smooth[start_f:end_f]
        seg_v = v_max_smooth[start_f:end_f]
        if len(seg_e) == 0:
            return False

        peak_e = float(np.max(seg_e))
        avg_e = float(np.mean(seg_e))
        if peak_e < 0.25 or avg_e < 0.08:
            return False

        # Au moins ~0.18s de vitesse réelle (évite les pics isolés sur 1 frame de bruit MediaPipe)
        min_moving_frames = max(3, int(0.18 * buf.fps))
        if int(np.sum(seg_v >= 0.22)) < min_moving_frames:
            return False

        # Amplitude spatiale réelle d'au moins une main (>= 5.5% de la diagonale de l'image)
        span_r = 0.0
        vr_mask = is_valid_R[start_f:end_f]
        if int(np.sum(vr_mask)) >= 2:
            pts_r = wr_R_2d[start_f:end_f][vr_mask]
            span_r = float(np.linalg.norm(np.ptp(pts_r, axis=0)))

        span_l = 0.0
        vl_mask = is_valid_L[start_f:end_f]
        if int(np.sum(vl_mask)) >= 2:
            pts_l = wr_L_2d[start_f:end_f][vl_mask]
            span_l = float(np.linalg.norm(np.ptp(pts_l, axis=0)))

        if max(span_r, span_l) < 0.055:
            return False

        # Au moins une main réellement détectée par MediaPipe Hands (évite les poignets Pose hallucinés)
        hand_slice = f225_matrix[start_f:end_f, 99:225]
        hand_frames = int(np.sum(np.any(hand_slice != 0.0, axis=1)))
        if hand_frames < max(3, int(0.20 * seg_len)):
            return False

        return True

    safety_margin = 0 if flush else max(4, int(0.25 * buf.fps))
    ready_signs = []
    for s in all_signs:
        sf = int(s["start_frame"])
        ef = int(s["end_frame"])
        seg_len = ef - sf
        overlap = max(0, buf.emitted_end_frame - sf)
        if ef <= buf.emitted_end_frame + 2:
            continue
        if overlap > max(2, int(0.25 * max(1, seg_len))):
            continue
        if (total_frames - ef) < safety_margin:
            continue
        if _is_valid_live_sign(sf, ef):
            ready_signs.append(s)

    if flush and not ready_signs and (total_frames - buf.emitted_end_frame) >= min_frames_needed:
        sf = buf.emitted_end_frame
        ef = total_frames
        if _is_valid_live_sign(sf, ef):
            sub_e = E_smooth[sf:ef]
            ready_signs.append({
                "sign_id": 1,
                "start_frame": sf,
                "end_frame": ef,
                "start_time": round(float(sf / buf.fps), 3),
                "end_time": round(float(ef / buf.fps), 3),
                "duration": round(float((ef - sf) / buf.fps), 3),
                "avg_energy": round(float(np.mean(sub_e)), 2),
                "peak_energy": round(float(np.max(sub_e)), 2),
                "dominant_hand": "both",
            })

    if not ready_signs:
        if flush:
            buf.reset()
        return jsonify({
            "status": "listening",
            "uuid": user_uuid,
            "buffered_frames": len(buf.features_225),
            "new_words": [],
            "predictions": [],
            "stats": stats_info,
        })

    # Enregistrement statistique ('inference_sign') pour chaque signe à classifier
    predictor = get_predictor(model_key)
    pad_f = 3

    sequences_batch = []
    valid_signs = []
    for s in ready_signs:
        ps = max(0, int(s["start_frame"]) - pad_f)
        pe = min(total_frames, int(s["end_frame"]) + pad_f)
        seq = f225_matrix[ps:pe]
        if len(seq) >= 2:
            stats_info = STATS_MANAGER.record(user_uuid, "inference_sign")
            sequences_batch.append(seq)
            valid_signs.append(s)

    new_words = []
    predictions_out = []

    if sequences_batch:
        probs_matrix = predictor.predict_sequences(sequences_batch)
        for s, probs in zip(valid_signs, probs_matrix):
            top_indices = np.argsort(probs)[::-1][:3]
            top_preds = []
            for rank, c_idx in enumerate(top_indices, start=1):
                conf = float(probs[c_idx])
                label = predictor.classes[c_idx] if c_idx < len(predictor.classes) else f"CLASSE_{c_idx}"
                top_preds.append({
                    "rank": rank,
                    "sign": label,
                    "class_id": int(c_idx),
                    "confidence": round(conf, 4),
                    "confidence_pct": round(conf * 100.0, 1),
                })

            best_word = top_preds[0]["sign"]
            new_words.append(best_word)
            predictions_out.append({
                "word": best_word,
                "confidence_pct": top_preds[0]["confidence_pct"],
                "start_time": s["start_time"],
                "end_time": s["end_time"],
                "duration": s["duration"],
                "dominant_hand": s.get("dominant_hand", "both"),
                "top_predictions": top_preds,
            })
            buf.emitted_end_frame = max(buf.emitted_end_frame, int(s["end_frame"]))

    if flush:
        buf.reset()

    return jsonify({
        "status": "detected" if new_words else "listening",
        "uuid": user_uuid,
        "model": predictor.model_key,
        "buffered_frames": len(buf.features_225),
        "new_words": new_words,
        "predictions": predictions_out,
        "stats": stats_info,
    })


def main():
    global DEFAULT_MODEL_KEY
    parser = argparse.ArgumentParser(description="Serveur Flask Temps Réel Kinesia")
    parser.add_argument("--host", default="127.0.0.1", help="Hôte d'écoute (défaut: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port d'écoute (défaut: 5000)")
    parser.add_argument("--model", default=DEFAULT_MODEL_KEY,
                        help=f"Modèle d'IA par défaut (défaut: {DEFAULT_MODEL_KEY})")
    parser.add_argument("--debug", action="store_true", help="Active le mode debug Flask")
    args = parser.parse_args()

    DEFAULT_MODEL_KEY = args.model

    try:
        get_predictor(DEFAULT_MODEL_KEY)
    except Exception as exc:
        print(f"[Avertissement] Pré-chargement du modèle '{DEFAULT_MODEL_KEY}' différé : {exc}")

    print("\n" + "=" * 70)
    print(f"SERVEUR FLASK KINESIA DÉMARRÉ SUR : http://{args.host}:{args.port}")
    print("Suivi statistique par UUID activé (sans limite de quota)")
    print("=" * 70)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
