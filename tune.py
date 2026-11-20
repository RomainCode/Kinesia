"""
tune.py - API d'Étalonnage et d'évaluation de la segmentation.

Rôle :
Évaluer et optimiser les hyperparamètres de segmentation temporelle (`segment.py`)
sur une collection de vidéos annotées, en retournant un dictionnaire Python standardisé
(et un export JSON optionnel).

UTILISATION :
1. Comme LIBRAIRIE Python :
    ```python
    import tune

    # Évaluer un jeu de paramètres sur le banc annoté
    eval_dict = tune.evaluate_dataset("boston_siblings_multi_gt.json", params="best_asl_multi_segmentation_params.json")

    # Lancer une optimisation complète
    best_dict = tune.tune_parameters("boston_siblings_multi_gt.json", output_json="best_params.json")
    ```

2. En LIGNE DE COMMANDE (CLI) :
    ```bash
    python tune.py --annotations boston_siblings_multi_gt.json --eval_only best_asl_multi_segmentation_params.json
    python tune.py --annotations boston_siblings_multi_gt.json -o best_asl_multi_segmentation_params.json
    ```
"""

import os
import sys
import glob
import json
import argparse
from typing import Optional, Union, Dict, Any, List, Tuple
import numpy as np
from scipy.optimize import differential_evolution, minimize

from extract import load_coordinates, NumpyEncoder
from segment import compute_kinematics, detect_sign_boundaries, load_segmentation_parameters


# =====================================================================
# 1. ÉVALUATION VECTORISÉE HAUTE PERFORMANCE
# =====================================================================

def evaluate_single_video(
    predicted_segments: List[Dict[str, Any]],
    gt_segments: List[Dict[str, Any]],
    tolerance_sec: float = 0.35
) -> Dict[str, Any]:
    """Évalue de manière vectorisée (NumPy) la segmentation d'une vidéo par rapport à sa vérité terrain."""
    n_gt = len(gt_segments)
    n_pred = len(predicted_segments)

    if n_pred == 0 or n_gt == 0:
        count_err = abs(n_pred - n_gt) / max(1, n_gt)
        count_acc = max(0.0, 1.0 - count_err)
        return {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "mean_iou": 0.0,
            "count_accuracy": round(count_acc, 4),
            "predicted_count": n_pred,
            "gt_count": n_gt,
            "score": round(0.20 * count_acc, 4)
        }

    pred_starts = np.array([s["start_time"] for s in predicted_segments], dtype=np.float32)
    pred_ends = np.array([s["end_time"] for s in predicted_segments], dtype=np.float32)
    pred_bounds = np.unique(np.concatenate([pred_starts, pred_ends])) # [[start prediction time, end prediction time],...]

    gt_starts = np.array([s["start_time"] for s in gt_segments], dtype=np.float32)
    gt_ends = np.array([s["end_time"] for s in gt_segments], dtype=np.float32)
    gt_bounds = np.unique(np.concatenate([gt_starts, gt_ends])) # idem but the true values

    diff_pred = np.abs(pred_bounds[:, None] - gt_bounds[None, :])
    tp_pred = np.sum(np.any(diff_pred <= tolerance_sec, axis=1))

    diff_gt = np.abs(gt_bounds[:, None] - pred_bounds[None, :])
    tp_gt = np.sum(np.any(diff_gt <= tolerance_sec, axis=1))

    # statistical values
    prec = float(tp_pred / max(1, len(pred_bounds)))
    rec = float(tp_gt / max(1, len(gt_bounds)))
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    inter = np.maximum(0.0, np.minimum(pred_ends[None, :], gt_ends[:, None]) - np.maximum(pred_starts[None, :], gt_starts[:, None]))
    union = (pred_ends[None, :] - pred_starts[None, :]) + (gt_ends[:, None] - gt_starts[:, None]) - inter
    iou_matrix = inter / np.maximum(union, 1e-6)
    mean_iou = float(np.mean(np.max(iou_matrix, axis=1)))

    count_err = abs(n_pred - n_gt) / max(1, n_gt)
    count_accuracy = float(max(0.0, 1.0 - count_err))

    score = 0.40 * f1 + 0.40 * mean_iou + 0.20 * count_accuracy

    return {
        "f1": round(f1, 4), # F1-score
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "mean_iou": round(mean_iou, 4), # mean intersection over union
        "count_accuracy": round(count_accuracy, 4),
        "predicted_count": n_pred, # z-score of the count
        "gt_count": n_gt, # true number of signs
        "score": round(score, 4) # score is cost function
    }


# =====================================================================
# 2. CHARGEMENT ET PRÉPARATION DU BANC MULTI-VIDÉOS
# =====================================================================

def load_annotations_dataset(annotations_source: Union[Dict[str, Any], List[Any], str], default_video: Optional[str] = None) -> List[Dict[str, Any]]:
    """Charge un dataset d'annotations depuis un dict, une liste, un fichier JSON ou un dossier."""
    """
    Example format : 
    {
      "description": "dataset",
      "videos": [
        {
          "video_path": "vid.mp4",
          "fps": 30.0,
          "gt_signs": [
            { "start_time": 0.30, "end_time": 0.80, "label": "BOSTON" },
            { "start_time": 0.87, "end_time": 1.23, "label": "LA" }
          ]
        },
        {
          "video_path": "vid_bis.mp4",
          "fps": 30.0,
          "gt_signs": [
            { "start_time": 0.53, "end_time": 0.67, "label": "REALLY" },
            { "start_time": 1.10, "end_time": 1.55, "label": "BROTHER" }
          ]
        }
      ]
    }
    """
    entries = []

    if isinstance(annotations_source, list):
        return annotations_source

    if isinstance(annotations_source, dict):
        data = annotations_source
    elif os.path.isdir(annotations_source):
        for jf in glob.glob(os.path.join(annotations_source, "*.json")):
            with open(jf, "r", encoding="utf-8") as f:
                content = json.load(f)
            vpath = content.get("video_path", content.get("source_video"))
            signs = content.get("gt_signs", content.get("signs", []))
            if vpath and signs:
                entries.append({"video_path": vpath, "gt_signs": signs})
        return entries
    else:
        if not os.path.exists(annotations_source):
            raise FileNotFoundError(f"Annotations introuvables : '{annotations_source}'")
        with open(annotations_source, "r", encoding="utf-8") as f:
            data = json.load(f)

    if isinstance(data, dict) and "videos" in data:
        for item in data["videos"]:
            vpath = item.get("video_path", item.get("source_video"))
            signs = item.get("gt_signs", item.get("signs", []))
            fps = item.get("fps", data.get("fps"))
            if vpath and signs:
                entries.append({"video_path": vpath, "gt_signs": signs, "fps": fps})
    elif isinstance(data, dict) and any(k.endswith((".mp4", ".avi", ".mov", ".mkv")) for k in data.keys()):
        for vpath, val in data.items():
            if isinstance(val, list):
                entries.append({"video_path": vpath, "gt_signs": val, "fps": None})
            elif isinstance(val, dict):
                entries.append({"video_path": vpath, "gt_signs": val.get("gt_signs", val.get("signs", [])), "fps": val.get("fps")})
    elif isinstance(data, dict):
        vpath = data.get("source_video", data.get("video_path", default_video))
        signs = data.get("gt_signs", data.get("signs", []))
        if vpath and signs:
            entries.append({"video_path": vpath, "gt_signs": signs, "fps": data.get("fps")})
    elif isinstance(data, list) and default_video:
        entries.append({"video_path": default_video, "gt_signs": data, "fps": None})

    return entries


def prepare_multi_video_dataset(entries: List[Dict[str, Any]], global_fps_override: Optional[float] = None, verbose: bool = True) -> List[Dict[str, Any]]:
    """Précalcule les trajectoires cinématiques de chaque vidéo via `extract.py` et `segment.py`."""
    dataset = []
    for idx, item in enumerate(entries, 1):
        vpath = item["video_path"]
        gt_signs = item["gt_signs"]
        fps_override = global_fps_override if global_fps_override is not None else item.get("fps")

        if not os.path.exists(vpath) and not os.path.exists(f"{vpath}.landmarks.pkl"):
            if verbose:
                print(f"  [ATTENTION] Vidéo introuvable : '{vpath}' (ignorée)")
            continue

        if verbose:
            print(f"[{idx}/{len(entries)}] Chargement cinématique : '{vpath}' ({len(gt_signs)} signes GT)...")

        coords_dict = load_coordinates(vpath, require_full_skeleton=False, fps_override=fps_override, verbose=False)
        kinematics = compute_kinematics(coords_dict)

        dataset.append({
            "video_path": vpath,
            "kinematics": kinematics,
            "gt_signs": gt_signs,
            "duration_sec": kinematics["N"] / kinematics["fps"]
        })

    if not dataset:
        raise ValueError("Aucune vidéo valide n'a pu être chargée.")
    return dataset


def evaluate_candidate_on_dataset(dataset: List[Dict[str, Any]], params: Dict[str, Any], tolerance_sec: float = 0.35) -> Dict[str, Any]:
    """Évalue un dictionnaire de paramètres sur le dataset multi-vidéos préchargé."""
    per_video_metrics = []
    f1_list, iou_list, count_acc_list = [], [], []
    total_pred, total_gt = 0, 0

    for item in dataset:
        seg = detect_sign_boundaries(item["kinematics"], **params)
        m = evaluate_single_video(seg["sign_segments"], item["gt_signs"], tolerance_sec=tolerance_sec)

        per_video_metrics.append({
            "video": os.path.basename(item["video_path"]),
            "f1": m["f1"],
            "mean_iou": m["mean_iou"],
            "count_accuracy": m["count_accuracy"],
            "predicted_count": m["predicted_count"],
            "gt_count": m["gt_count"],
            "score": m["score"]
        })

        f1_list.append(m["f1"])
        iou_list.append(m["mean_iou"])
        count_acc_list.append(m["count_accuracy"])
        total_pred += m["predicted_count"]
        total_gt += m["gt_count"]

    macro_f1 = float(np.mean(f1_list))
    macro_iou = float(np.mean(iou_list))
    macro_count_acc = float(np.mean(count_acc_list))
    macro_score = 0.40 * macro_f1 + 0.40 * macro_iou + 0.20 * macro_count_acc

    return {
        "global_macro_score": round(macro_score, 4),
        "macro_metrics": {
            "macro_f1": round(macro_f1, 4),
            "macro_iou": round(macro_iou, 4),
            "macro_count_accuracy": round(macro_count_acc, 4),
            "total_predicted_signs": total_pred,
            "total_gt_signs": total_gt
        },
        "per_video_breakdown": per_video_metrics,
        "parameters": params
    }


# =====================================================================
# 3. ENCADREMENT CONTINU DES PARAMÈTRES (BOUNDS) & OPTIMISATION CONTINUE
# =====================================================================

# Définition pure par intervalles [min, max] (aucune liste de valeurs figées en dur)
PARAMETER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "min_sign_sec": (0.15, 0.55),
    "prominence": (0.04, 0.45),
    "velocity_thresh": (0.25, 1.10),
    "signing_space_margin": (0.05, 0.38),
    "gap_max_sec": (0.10, 0.55),
    "valley_rel_depth": (0.15, 0.65),
    "min_peak_thresh": (0.10, 0.65),
    "min_split_ratio": (1.20, 2.20),
    "epenthesis_trim_ratio": (0.00, 0.45),
    "curvature_weight": (0.00, 0.50),
}


def evaluate_dataset(
    annotations_source: Union[Dict[str, Any], str],
    params: Optional[Union[Dict[str, Any], str]] = None,
    tolerance_sec: float = 0.35,
    fps_override: Optional[float] = None,
    output_json: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """API : Évalue un jeu d'hyperparamètres sur un banc d'annotations et retourne un dict."""
    entries = load_annotations_dataset(annotations_source)
    dataset = prepare_multi_video_dataset(entries, global_fps_override=fps_override, verbose=verbose)
    resolved_params = load_segmentation_parameters(params)
    res = evaluate_candidate_on_dataset(dataset, resolved_params, tolerance_sec=tolerance_sec)

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    return res


def tune_parameters(
    annotations_source: Union[Dict[str, Any], str],
    output_json: Optional[str] = "best_asl_multi_segmentation_params.json",
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fast_mode: bool = False,
    maxiter: Optional[int] = None,
    popsize: Optional[int] = None,
    tolerance_sec: float = 0.35,
    fps_override: Optional[float] = None,
    seed: int = 42,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    API : Optimise les hyperparamètres dans un espace continu borné `[min, max]^D`
    en minimisant la fonction de coût `J(θ) = -Score(θ)` via.
    """
    entries = load_annotations_dataset(annotations_source)
    dataset = prepare_multi_video_dataset(entries, global_fps_override=fps_override, verbose=verbose)

    active_bounds = {**PARAMETER_BOUNDS, **(bounds or {})}
    param_names = list(active_bounds.keys())
    scipy_bounds = [active_bounds[k] for k in param_names]
    dim = len(param_names)

    def vector_to_params(x: np.ndarray) -> Dict[str, Any]:
        p = {
            name: round(float(np.clip(val, active_bounds[name][0], active_bounds[name][1])), 4)
            for name, val in zip(param_names, x)
        }
        p["enable_sub_split"] = True
        return p

    state = {
        "eval_count": 0,
        "best_score": -1.0,
        "best_result": None,
    }

    def cost_function(x: np.ndarray) -> float:
        """Fonction de coût à minimiser : J(x) = -global_macro_score(x)."""
        params = vector_to_params(x)
        res = evaluate_candidate_on_dataset(dataset, params, tolerance_sec=tolerance_sec)
        score = res["global_macro_score"]
        state["eval_count"] += 1

        if score > state["best_score"]:
            state["best_score"] = score
            state["best_result"] = res
            if output_json:
                payload_tmp = {
                    "optimization_mode": "continuous_bounded_differential_evolution_and_powell",
                    "dimensions": dim,
                    "parameter_bounds": {k: list(v) for k, v in active_bounds.items()},
                    "total_evaluations": state["eval_count"],
                    "training_videos_count": len(dataset),
                    "training_videos": [d["video_path"] for d in dataset],
                    "total_gt_signs": res["macro_metrics"]["total_gt_signs"],
                    "global_macro_score": res["global_macro_score"],
                    "macro_metrics": res["macro_metrics"],
                    "per_video_breakdown": res["per_video_breakdown"],
                    "best_parameters": res["parameters"],
                }
                with open(output_json, "w", encoding="utf-8") as f:
                    json.dump(payload_tmp, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
            if verbose:
                m = res["macro_metrics"]
                print(
                    f"  [Eval #{state['eval_count']:04d}] Nouveau meilleur score : {score:.4f} "
                    f"(F1={m['macro_f1']:.3f}, IoU={m['macro_iou']:.3f}, "
                    f"Count={m['total_predicted_signs']}/{m['total_gt_signs']})"
                )
        return -score

    if verbose:
        print("\n" + "=" * 72)
        print(f"OPTIMISATION CONTINUE")
        print("=" * 72)
        for k, (low, high) in active_bounds.items():
            print(f"  • {k:<24} in [{low:.3f}, {high:.3f}]")
        print("-" * 72)

    # 1. Point de départ au centre géométrique de l'encadrement [min, max] (aucune valeur prédéfinie)
    x_center = np.array(
        [0.5 * (active_bounds[k][0] + active_bounds[k][1]) for k in param_names],
        dtype=np.float64,
    )
    cost_function(x_center)

    # 2. Exploration globale continue par évolution différentielle
    maxiter_de = maxiter if maxiter is not None else (6 if fast_mode else 18)
    popsize_de = popsize if popsize is not None else (4 if fast_mode else 6)
    if verbose:
        print(
            f"\n[Étape 1/2] Exploration Globale Continue "
            f"(Differential Evolution, dim={dim}, maxiter={maxiter_de}, popsize={popsize_de})..."
        )

    differential_evolution(
        cost_function,
        bounds=scipy_bounds,
        maxiter=maxiter_de,
        popsize=popsize_de,
        init="latinhypercube",
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=seed,
        polish=False,
        updating="immediate",
    )

    # 3. Descente directionnelle continue (Méthode de Powell sur la fonction de coût)
    best_x_de = np.array([state["best_result"]["parameters"][k] for k in param_names], dtype=np.float64)
    if verbose:
        print(f"\n[Étape 2/2] Descente Directionnelle Continue (Powell Minimize sur J(θ) = -Score)...")

    minimize(
        cost_function,
        x0=best_x_de,
        method="Powell",
        bounds=scipy_bounds,
        options={
            "maxfev": (80 if fast_mode else 220),
            "xtol": 1e-3,
            "ftol": 1e-4,
        },
    )

    best = state["best_result"]
    if verbose:
        print(f"\nOptimisation terminée en {state['eval_count']} évaluations | Score optimal : {best['global_macro_score']:.4f}")

    payload = {
        "optimization_mode": "continuous_bounded_differential_evolution_and_powell",
        "dimensions": dim,
        "parameter_bounds": {k: list(v) for k, v in active_bounds.items()},
        "total_evaluations": state["eval_count"],
        "training_videos_count": len(dataset),
        "training_videos": [d["video_path"] for d in dataset],
        "total_gt_signs": best["macro_metrics"]["total_gt_signs"],
        "global_macro_score": best["global_macro_score"],
        "macro_metrics": best["macro_metrics"],
        "per_video_breakdown": best["per_video_breakdown"],
        "best_parameters": best["parameters"],
    }

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        if verbose:
            print(f"Meilleurs paramètres sauvegardés dans : '{output_json}'")

    return payload


def main():
    parser = argparse.ArgumentParser(
        description="tune.py - API d'évaluation et d'optimisation multi-vidéos de la segmentation"
    )
    parser.add_argument("--annotations", required=True,
                        help="Fichier JSON ou dossier contenant les annotations de vérité terrain")
    parser.add_argument("--eval_only", default=None,
                        help="Évalue uniquement un fichier JSON d'hyperparamètres existant")
    parser.add_argument("-o", "--output", default=None,
                        help="Fichier JSON de sauvegarde des meilleurs paramètres ou du rapport d'évaluation")
    parser.add_argument("--tolerance", type=float, default=0.35,
                        help="Tolérance temporelle en secondes sur les frontières (défaut: 0.35)")
    parser.add_argument("--fps", type=float, default=None,
                        help="Forcer le framerate (FPS)")
    parser.add_argument("--fast", action="store_true",
                        help="Mode d'exploration rapide (maxiter=6, popsize=4)")
    parser.add_argument("--maxiter", type=int, default=None,
                        help="Nombre de générations d'Évolution Différentielle (défaut: 18, ou 6 en --fast)")
    parser.add_argument("--popsize", type=int, default=None,
                        help="Multiplicateur de taille de population par dimension (défaut: 6, ou 4 en --fast)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Mode silencieux")
    args = parser.parse_args()

    is_verbose = not args.quiet

    if args.eval_only:
        res = evaluate_dataset(
            annotations_source=args.annotations,
            params=args.eval_only,
            tolerance_sec=args.tolerance,
            fps_override=args.fps,
            output_json=args.output,
            verbose=is_verbose
        )
    else:
        target_out = args.output or "best_asl_multi_segmentation_params.json"
        res = tune_parameters(
            annotations_source=args.annotations,
            output_json=target_out,
            fast_mode=args.fast,
            maxiter=args.maxiter,
            popsize=args.popsize,
            tolerance_sec=args.tolerance,
            fps_override=args.fps,
            verbose=is_verbose
        )

    if is_verbose:
        m = res["macro_metrics"]
        print("\n" + "=" * 72)
        print(f"RÉSULTATS D'ÉVALUATION MULTI-VIDÉOS (SCORE GLOBAL = {res['global_macro_score']:.4f})")
        print("=" * 72)
        print(f"Macro F1-Score       : {m['macro_f1']:.4f}")
        print(f"Macro IoU            : {m['macro_iou']:.4f}")
        print(f"Macro Count Accuracy : {m['macro_count_accuracy']:.4f}")
        print(f"Signes Détectés      : {m['total_predicted_signs']} / {m['total_gt_signs']} GT")
        print("-" * 72)
        print(f"{'Vidéo':<28} | {'F1':<7} | {'IoU':<7} | {'Signes (Préd / GT)':<20} | {'Score'}")
        print("-" * 72)
        for pv in res["per_video_breakdown"]:
            s_str = f"{pv['predicted_count']} / {pv['gt_count']}"
            print(f"{pv['video']:<28} | {pv['f1']:<7.3f} | {pv['mean_iou']:<7.3f} | {s_str:<20} | {pv['score']:.4f}")
        print("=" * 72)


if __name__ == "__main__":
    main()
