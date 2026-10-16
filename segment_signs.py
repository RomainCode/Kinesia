"""
Temporal Sign Language Boundary Detection (SLBD) / Temporal Action Segmentation
Approche 1 : Heuristiques Cinématiques et Géométriques (Zero-Shot / Real-Time)

Fonctionnalités :
1. Extraction des repères 2D/3D (buste + mains) image par image via MediaPipe Holistic.
2. Calcul des vitesses instantanées des poignets et des doigts : v_t = ||p_t - p_{t-1}||_2.
3. Calcul de l'énergie cinétique, de la courbure de trajectoire (changements de direction) et de la dispersion des mains.
4. Lissage par filtre de Savitzky-Golay pour éliminer le bruit haute fréquence du tracker.
5. Détection de crêtes et de vallées (Peak-Valley Detection) pour identifier les transitions (Movement Epenthesis).
6. Découpage automatique des signes individuels (intervalles début/fin en frames et secondes).
7. Export JSON des frontières temporelles, tracé graphique diagnostique, vidéo annotée avec HUD cinématique et découpage des clips vidéo.
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================================================
# 1. EXTRACTION DES REPÈRES SQUELETTIQUES AVEC MEDIAPIPE
# =====================================================================

def extract_video_landmarks(video_path, model_path="holistic_landmarker.task", use_cache=True):
    """
    Extrait les trajectoires des poignets, doigts et buste sur l'ensemble de la vidéo.
    Met en cache les résultats pour accélérer les exécutions ultérieures.
    """
    cache_path = f"{video_path}.landmarks.pkl"
    if use_cache and os.path.exists(cache_path):
        print(f"Chargement des repères cinématiques depuis le cache : '{cache_path}'...")
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            pass

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Le fichier modèle MediaPipe '{model_path}' est introuvable.")
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la vidéo '{video_path}'.")
        
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\nLecture vidéo : {width}x{height} | {fps:.2f} FPS | {total_frames} frames ({total_frames / fps:.2f}s)")
    print("Extraction des trajectoires cinématiques avec MediaPipe Holistic...")
    
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5
    )
    
    wrist_R = []
    wrist_L = []
    fingers_R = []
    fingers_L = []
    shoulders_y = []
    landmarks_cache = []
    
    frame_idx = 0
    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            ts_ms = int((frame_idx / fps) * 1000)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, ts_ms)
            
            # Stockage pour annotation ultérieure
            landmarks_cache.append({
                'pose': res.pose_landmarks,
                'rh': res.right_hand_landmarks,
                'lh': res.left_hand_landmarks
            })
            
            # --- MAIN DROITE ---
            r_wrist = None
            r_fingers = None
            if res.right_hand_landmarks and len(res.right_hand_landmarks) > 0:
                rh = res.right_hand_landmarks
                r_wrist = np.array([rh[0].x, rh[0].y, rh[0].z], dtype=np.float32)
                # Bouts des doigts (4: pouce, 8: index, 12: majeur, 16: annulaire, 20: auriculaire)
                tips = [rh[4], rh[8], rh[12], rh[16], rh[20]]
                r_fingers = np.mean([[p.x, p.y, p.z] for p in tips], axis=0).astype(np.float32)
            elif res.pose_landmarks and len(res.pose_landmarks) > 16:
                p = res.pose_landmarks[16]
                r_wrist = np.array([p.x, p.y, p.z], dtype=np.float32)
                r_fingers = r_wrist.copy()
            wrist_R.append(r_wrist)
            fingers_R.append(r_fingers)
            
            # --- MAIN GAUCHE ---
            l_wrist = None
            l_fingers = None
            if res.left_hand_landmarks and len(res.left_hand_landmarks) > 0:
                lh = res.left_hand_landmarks
                l_wrist = np.array([lh[0].x, lh[0].y, lh[0].z], dtype=np.float32)
                tips = [lh[4], lh[8], lh[12], lh[16], lh[20]]
                l_fingers = np.mean([[p.x, p.y, p.z] for p in tips], axis=0).astype(np.float32)
            elif res.pose_landmarks and len(res.pose_landmarks) > 15:
                p = res.pose_landmarks[15]
                l_wrist = np.array([p.x, p.y, p.z], dtype=np.float32)
                l_fingers = l_wrist.copy()
            wrist_L.append(l_wrist)
            fingers_L.append(l_fingers)
            
            # Épaules (pour estimer la hauteur de repos)
            sh_y = 0.5
            if res.pose_landmarks and len(res.pose_landmarks) > 12:
                sh_y = 0.5 * (res.pose_landmarks[11].y + res.pose_landmarks[12].y)
            shoulders_y.append(sh_y)
            
            frame_idx += 1
            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / max(1, total_frames)) * 100.0
                print(f"  > [{pct:5.1f}%] {frame_idx}/{total_frames} frames analysées...")
                
    cap.release()
    result = {
        'wrist_R': wrist_R,
        'wrist_L': wrist_L,
        'fingers_R': fingers_R,
        'fingers_L': fingers_L,
        'shoulders_y': shoulders_y,
        'fps': fps,
        'width': width,
        'height': height,
        'total_frames': frame_idx
    }
    if use_cache:
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(result, f)
            print(f"Repères cinématiques sauvegardés dans le cache : '{cache_path}'")
        except Exception:
            pass
    return result


# =====================================================================
# 2. CALCULS CINÉMATIQUES ET FILTRAGE DE SAVITZKY-GOLAY
# =====================================================================

def interpolate_missing_trajectory(traj_list):
    """Interpole linéairement les éventuelles frames où les mains n'ont pas été détectées."""
    N = len(traj_list)
    arr = np.zeros((N, 3), dtype=np.float32)
    valid_indices = [i for i, p in enumerate(traj_list) if p is not None]
    
    if not valid_indices:
        return arr
        
    for i in range(N):
        if traj_list[i] is not None:
            arr[i] = traj_list[i]
        else:
            # Recherche des plus proches voisins valides
            prev_idx = max([v for v in valid_indices if v < i], default=valid_indices[0])
            next_idx = min([v for v in valid_indices if v > i], default=valid_indices[-1])
            if prev_idx == next_idx:
                arr[i] = traj_list[prev_idx]
            else:
                alpha = (i - prev_idx) / (next_idx - prev_idx)
                arr[i] = (1 - alpha) * traj_list[prev_idx] + alpha * traj_list[next_idx]
    return arr


def compute_kinematics(data):
    """
    Calcule la vitesse, l'énergie cinétique, l'accélération et les inversions de direction (courbure).
    """
    fps = data['fps']
    N = data['total_frames']
    
    # Interpolation continue des trajectoires
    wr_R = interpolate_missing_trajectory(data['wrist_R'])
    wr_L = interpolate_missing_trajectory(data['wrist_L'])
    fg_R = interpolate_missing_trajectory(data['fingers_R'])
    fg_L = interpolate_missing_trajectory(data['fingers_L'])
    sh_y = np.array(data['shoulders_y'], dtype=np.float32)
    
    # 1. Vecteurs déplacements instantanés
    disp_r = np.diff(wr_R, axis=0, prepend=wr_R[0:1])
    disp_l = np.diff(wr_L, axis=0, prepend=wr_L[0:1])
    
    # 2. Vitesses instantanées (v_t = ||p_t - p_{t-1}|| * FPS)
    v_wr_R = np.linalg.norm(disp_r, axis=1) * fps
    v_wr_L = np.linalg.norm(disp_l, axis=1) * fps
    
    v_fg_R = np.linalg.norm(np.diff(fg_R, axis=0, prepend=fg_R[0:1]), axis=1) * fps
    v_fg_L = np.linalg.norm(np.diff(fg_L, axis=0, prepend=fg_L[0:1]), axis=1) * fps
    
    # 3. Énergie cinétique combinée (Poignets + dynamique fine des doigts)
    # E_k = 0.5 * (v_wrist^2 + 0.3 * v_fingers^2)
    E_R = 0.5 * (v_wr_R**2 + 0.3 * v_fg_R**2)
    E_L = 0.5 * (v_wr_L**2 + 0.3 * v_fg_L**2)
    E_total = E_R + E_L
    
    # 4. Accélération (variation de vitesse)
    a_R = np.abs(np.diff(v_wr_R, prepend=v_wr_R[0])) * fps
    a_L = np.abs(np.diff(v_wr_L, prepend=v_wr_L[0])) * fps
    
    # 5. Courbure de trajectoire / Changement angulaire de direction
    def compute_direction_change(disp):
        norms = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-6
        unit_tangents = disp / norms
        dots = np.sum(unit_tangents[:-1] * unit_tangents[1:], axis=1)
        dots = np.clip(dots, -1.0, 1.0)
        angles = np.arccos(dots)  # en radians (0 = même direction, pi = demi-tour)
        return np.pad(angles, (1, 0), mode='edge')
        
    curvature_R = compute_direction_change(disp_r)
    curvature_L = compute_direction_change(disp_l)
    curvature_max = np.maximum(curvature_R, curvature_L)
    
    # 6. Lissage par filtre de Savitzky-Golay (Section 1)
    # Un filtre Savitzky-Golay préserve la netteté des vallées et des inversions de vitesse
    window_length = 11
    if window_length >= N:
        window_length = max(3, N if N % 2 != 0 else N - 1)
        
    E_smooth = savgol_filter(E_total, window_length=window_length, polyorder=2)
    E_smooth = np.maximum(E_smooth, 0.0)
    
    v_R_smooth = savgol_filter(v_wr_R, window_length=window_length, polyorder=2)
    v_L_smooth = savgol_filter(v_wr_L, window_length=window_length, polyorder=2)
    
    return {
        'E_raw': E_total,
        'E_smooth': E_smooth,
        'v_R': v_wr_R,
        'v_L': v_wr_L,
        'v_R_smooth': v_R_smooth,
        'v_L_smooth': v_L_smooth,
        'curvature': curvature_max,
        'wr_R': wr_R,
        'wr_L': wr_L,
        'sh_y': sh_y,
        'fps': fps,
        'N': N
    }


# =====================================================================
# 3. LOGIQUE DE SEGMENTATION (PEAK-VALLEY & SEUIL ADAPTATIF)
# =====================================================================

def detect_sign_boundaries(kinematics, min_sign_sec=0.4, valley_prominence_factor=0.2):
    """
    Détecte les frontières entre signes (Movement Epenthesis) :
    - Dips d'énergie cinétique (vallées de vitesse)
    - Changements soudains d'inflexion / direction
    - Distingue les phases de repos des phases actives de signes
    """
    fps = kinematics['fps']
    N = kinematics['N']
    E_smooth = kinematics['E_smooth']
    curvature = kinematics['curvature']
    sh_y = kinematics['sh_y']
    wr_R_y = kinematics['wr_R'][:, 1]
    wr_L_y = kinematics['wr_L'][:, 1]
    
    min_dist_frames = int(min_sign_sec * fps)
    
    # Seuil adaptatif : repos vs activité
    # Les mains au repos sont généralement basses (y > épaules + 0.25) et quasi immobiles
    is_hands_low = (wr_R_y > (sh_y + 0.20)) & (wr_L_y > (sh_y + 0.20))
    low_energy_thresh = np.percentile(E_smooth, 30) + 1e-4
    is_resting = is_hands_low & (E_smooth < low_energy_thresh * 1.5)
    
    # 1. Détection des vallées d'énergie cinétique (creux de vitesse entre deux mouvements)
    std_energy = np.std(E_smooth)
    prominence = max(0.05, std_energy * valley_prominence_factor)
    valleys, properties = find_peaks(-E_smooth, distance=min_dist_frames, prominence=prominence)
    
    # 2. Détection des fortes inversions de direction (demi-tours rapides)
    # Courbure supérieure à 110 degrés (~1.9 rad)
    sharp_turns, _ = find_peaks(curvature, distance=min_dist_frames, height=1.8)
    
    # Union des frontières candidates
    all_candidate_boundaries = sorted(set(list(valleys) + list(sharp_turns)))
    
    # Filtrer les frontières trop proches
    filtered_boundaries = []
    for b in all_candidate_boundaries:
        if not filtered_boundaries or (b - filtered_boundaries[-1]) >= min_dist_frames:
            filtered_boundaries.append(b)
            
    # 3. Construction des intervalles de signes (Stroke phases)
    # Un signe commence après la phase de repos / transition et se termine au creux suivant
    sign_segments = []
    
    # Identifier les blocs d'activité
    active_mask = ~is_resting
    
    # Découpage en segments délimités par les frontières
    points_of_split = [0] + filtered_boundaries + [N - 1]
    
    for i in range(len(points_of_split) - 1):
        start_f = points_of_split[i]
        end_f = points_of_split[i + 1]
        
        # Vérifier si ce segment contient une activité significative (pas du repos pur)
        seg_active_ratio = np.mean(active_mask[start_f:end_f])
        seg_energy_mean = np.mean(E_smooth[start_f:end_f])
        
        # Condition pour être un vrai signe :
        # - Durée minimale (au moins min_sign_sec)
        # - Contient de l'énergie cinétique au-dessus du bruit de repos
        # - Mains actives (pas posées le long du corps tout le temps)
        if (end_f - start_f) >= min_dist_frames and (seg_active_ratio > 0.40 or seg_energy_mean > low_energy_thresh):
            # Recadrer les extrémités pour enlever d'éventuels frames mortes au début ou fin
            sign_segments.append({
                'sign_id': len(sign_segments) + 1,
                'start_frame': int(start_f),
                'end_frame': int(end_f),
                'start_time': round(float(start_f / fps), 3),
                'end_time': round(float(end_f / fps), 3),
                'duration': round(float((end_f - start_f) / fps), 3),
                'avg_energy': round(float(seg_energy_mean), 2)
            })
            
    return {
        'boundaries': [int(b) for b in filtered_boundaries],
        'valleys': [int(v) for v in valleys],
        'sharp_turns': [int(s) for s in sharp_turns],
        'is_resting': is_resting,
        'sign_segments': sign_segments
    }


# =====================================================================
# 4. EXPORT VISUEL (GRAPHIQUE, VIDÉO ANNOTÉE ET CLIPS DÉCOUPÉS)
# =====================================================================

def plot_segmentation_diagnostics(kinematics, segmentation, output_plot_path="sign_segmentation_plot.png"):
    """
    Génère un graphique scientifique illustrant la courbe d'énergie cinétique,
    le lissage Savitzky-Golay, les vallées détectées et les segments de signes.
    """
    fps = kinematics['fps']
    N = kinematics['N']
    time_axis = np.arange(N) / fps
    E_raw = kinematics['E_raw']
    E_smooth = kinematics['E_smooth']
    boundaries = segmentation['boundaries']
    segments = segmentation['sign_segments']
    
    plt.figure(figsize=(15, 8))
    
    # 1. Énergie cinétique et détection de frontières
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, E_raw, color='lightgray', alpha=0.6, label="Énergie cinétique brute (E_k)")
    plt.plot(time_axis, E_smooth, color='#1f77b4', linewidth=2.0, label="Lissée (Filtre Savitzky-Golay)")
    
    # Vallées / Frontières (Dips de vitesse)
    for b in boundaries:
        plt.axvline(x=b / fps, color='crimson', linestyle='--', alpha=0.8)
    if boundaries:
        plt.scatter([b / fps for b in boundaries], [E_smooth[b] for b in boundaries],
                    color='red', marker='v', s=80, zorder=5, label="Frontières détectées (Movement Epenthesis)")
        
    # Bandes colorées pour chaque signe
    colors = ['#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf']
    for idx, seg in enumerate(segments):
        c = colors[idx % len(colors)]
        plt.axvspan(seg['start_time'], seg['end_time'], color=c, alpha=0.15,
                    label=f"Signes" if idx == 0 else None)
        mid_time = (seg['start_time'] + seg['end_time']) / 2.0
        plt.text(mid_time, np.max(E_smooth) * 0.85, f"Signe #{seg['sign_id']}",
                 horizontalalignment='center', fontweight='bold', color=c, fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor='white', edgecolor=c, alpha=0.8))
        
    plt.title("Détection Temporelle des Frontières de Signes (Kinematic Peaks & Valleys)", fontsize=14, fontweight='bold')
    plt.ylabel("Énergie Cinétique (v²)", fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc="upper right")
    
    # 2. Vitesse des deux poignets et courbure
    plt.subplot(2, 1, 2)
    plt.plot(time_axis, kinematics['v_R_smooth'], color='#e41a1c', label="Vitesse Poignet Droit")
    plt.plot(time_axis, kinematics['v_L_smooth'], color='#377eb8', label="Vitesse Poignet Gauche")
    plt.plot(time_axis, kinematics['curvature'], color='darkorange', alpha=0.5, linestyle=':', label="Courbure / Inversion direction (rad)")
    
    for b in boundaries:
        plt.axvline(x=b / fps, color='crimson', linestyle='--', alpha=0.4)
        
    plt.xlabel("Temps (secondes)", fontsize=11)
    plt.ylabel("Vitesse (norm units/sec)", fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(output_plot_path, dpi=300)
    plt.close()
    print(f"Graphique diagnostique sauvegardé sous : '{output_plot_path}'")


def export_sign_clips(video_path, segments, output_dir="detected_signs"):
    """Découpe et sauvegarde chaque signe sous forme de clip vidéo individuel."""
    if not segments:
        print("Aucun signe à exporter.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    print(f"\nExportation des {len(segments)} clips de signes vers '{output_dir}/'...")
    for seg in segments:
        out_clip_path = os.path.join(output_dir, f"sign_{seg['sign_id']:03d}_{seg['start_time']}s_to_{seg['end_time']}s.mp4")
        writer = cv2.VideoWriter(out_clip_path, fourcc, fps, (width, height))
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, seg['start_frame'])
        for f in range(seg['start_frame'], seg['end_frame'] + 1):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
        writer.release()
        print(f"  > Clip créé : {os.path.basename(out_clip_path)} ({seg['duration']}s)")
        
    cap.release()


def render_annotated_video(video_path, kinematics, segmentation, output_video_path="output_segmented.mp4"):
    """
    Crée une vidéo annotée avec les squelettes, le statut de chaque frame
    (Signe actif, transition ou repos) et un mini-graphe d'énergie cinétique temps réel.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    N = kinematics['N']
    E_smooth = kinematics['E_smooth']
    max_E = max(1e-4, np.max(E_smooth))
    boundaries = set(segmentation['boundaries'])
    segments = segmentation['sign_segments']
    
    # Carte rapide : frame -> sign_id
    frame_to_sign = {}
    for seg in segments:
        for f in range(seg['start_frame'], seg['end_frame'] + 1):
            frame_to_sign[f] = seg['sign_id']
            
    print(f"\nGénération de la vidéo annotée : '{output_video_path}'...")
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx >= N:
            break
            
        current_time = frame_idx / fps
        sign_id = frame_to_sign.get(frame_idx, None)
        is_boundary = frame_idx in boundaries
        
        # 1. Bandeau supérieur (HUD)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 80), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        
        # Texte de statut
        if is_boundary:
            status_text = "FRONTIERE (Movement Epenthesis)"
            status_color = (0, 165, 255)  # Orange
        elif sign_id is not None:
            status_text = f"SIGNE #{sign_id} (Stroke Phase)"
            status_color = (0, 255, 0)    # Vert
        else:
            status_text = "TRANSITION / REPOS"
            status_color = (180, 180, 180)  # Gris
            
        cv2.putText(frame, f"Frame {frame_idx:04d} | {current_time:5.2f}s", (25, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(frame, status_text, (25, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2, cv2.LINE_AA)
                    
        # 2. Mini-graphe d'énergie cinétique en bas à droite
        graph_w, graph_h = 320, 90
        gx, gy = width - graph_w - 20, height - graph_h - 20
        cv2.rectangle(frame, (gx, gy), (gx + graph_w, gy + graph_h), (30, 30, 30), -1)
        cv2.rectangle(frame, (gx, gy), (gx + graph_w, gy + graph_h), (100, 100, 100), 1)
        
        # Tracé de la courbe dans le mini-graphe
        window_size = 80
        start_w = max(0, frame_idx - window_size // 2)
        end_w = min(N, start_w + window_size)
        
        pts = []
        for fi in range(start_w, end_w):
            x_pos = int(gx + ((fi - start_w) / window_size) * graph_w)
            norm_val = E_smooth[fi] / max_E
            y_pos = int(gy + graph_h - (norm_val * (graph_h - 10)) - 5)
            pts.append((x_pos, y_pos))
            
        if len(pts) > 1:
            for p1, p2 in zip(pts[:-1], pts[1:]):
                cv2.line(frame, p1, p2, (0, 200, 255), 2, cv2.LINE_AA)
                
        # Curseur rouge de la frame actuelle
        cursor_x = int(gx + ((frame_idx - start_w) / window_size) * graph_w)
        cv2.line(frame, (cursor_x, gy), (cursor_x, gy + graph_h), (0, 0, 255), 2)
        cv2.putText(frame, "Energie Cinetique", (gx + 10, gy + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                    
        out.write(frame)
        frame_idx += 1
        
    cap.release()
    out.release()
    print(f"Vidéo annotée générée avec succès : '{output_video_path}'")


# =====================================================================
# 5. PROGRAMME PRINCIPAL
# =====================================================================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def main():
    parser = argparse.ArgumentParser(
        description="Temporal Sign Language Boundary Detection (SLBD) - Kinematic Heuristics"
    )
    parser.add_argument("video_path", help="Chemin vers la vidéo d'entrée (.mp4, .avi, etc.)")
    parser.add_argument("--model", default="holistic_landmarker.task", help="Chemin vers holistic_landmarker.task")
    parser.add_argument("--min_sign_sec", type=float, default=0.35, help="Durée minimale d'un signe en secondes (défaut: 0.35)")
    parser.add_argument("--prominence", type=float, default=0.20, help="Facteur de proéminence des vallées de vitesse (défaut: 0.20)")
    parser.add_argument("--export_json", default="sign_boundaries.json", help="Chemin du fichier JSON de sortie")
    parser.add_argument("--plot", default="sign_segmentation_plot.png", help="Chemin du graphique diagnostique")
    parser.add_argument("--save_video", default="output_segmented.mp4", help="Chemin de la vidéo annotée de sortie")
    parser.add_argument("--export_clips", action="store_true", help="Découpe chaque signe détecté en clip vidéo individuel")
    parser.add_argument("--no_cache", action="store_true", help="Ne pas réutiliser les repères squelettiques en cache")
    args = parser.parse_args()
    
    # 1. Extraction des repères
    data = extract_video_landmarks(args.video_path, model_path=args.model, use_cache=not args.no_cache)
    
    # 2. Cinématique (vitesse, énergie, courbure, Savitzky-Golay)
    kinematics = compute_kinematics(data)
    
    # 3. Détection des frontières et segmentation des signes
    segmentation = detect_sign_boundaries(
        kinematics,
        min_sign_sec=args.min_sign_sec,
        valley_prominence_factor=args.prominence
    )
    
    # 4. Affichage du bilan dans la console
    segments = segmentation['sign_segments']
    print("\n" + "=" * 70)
    print("RÉSULTATS DE LA SEGMENTATION TEMPORELLE DES SIGNES (SLBD)")
    print("=" * 70)
    print(f"Nombre total de signes détectés : {len(segments)}")
    print("-" * 70)
    print(f"{'ID':<6} | {'Début (Frame)':<14} | {'Fin (Frame)':<12} | {'Temps (s)':<18} | {'Durée (s)':<10}")
    print("-" * 70)
    for seg in segments:
        time_str = f"{seg['start_time']:5.2f}s -> {seg['end_time']:5.2f}s"
        print(f"#{seg['sign_id']:<5} | {seg['start_frame']:<14} | {seg['end_frame']:<12} | {time_str:<18} | {seg['duration']:<10.2f}")
    print("=" * 70)
    
    # 5. Export JSON
    json_data = {
        'source_video': args.video_path,
        'fps': kinematics['fps'],
        'total_frames': kinematics['N'],
        'total_signs_detected': len(segments),
        'boundaries_frames': segmentation['boundaries'],
        'signs': segments
    }
    with open(args.export_json, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=4, cls=NumpyEncoder)
    print(f"\nDonnées de segmentation exportées dans : '{args.export_json}'")
    
    # 6. Graphique diagnostique
    if args.plot:
        plot_segmentation_diagnostics(kinematics, segmentation, output_plot_path=args.plot)
        
    # 7. Vidéo annotée
    if args.save_video:
        render_annotated_video(args.video_path, kinematics, segmentation, output_video_path=args.save_video)
        
    # 8. Export clips individuels
    if args.export_clips:
        export_sign_clips(args.video_path, segments, output_dir="detected_signs")
        
    print("\nSegmentation terminée avec succès !")


if __name__ == "__main__":
    main()
