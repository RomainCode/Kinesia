import cv2
import time
import json
import numpy as np

# Importation de vos classes (assurez-vous qu'elles sont dans le meme dossier)
from skeleton_detector import SkeletonDetector
from skeleton_normalizer import SkeletonNormalizer

def numpy_to_python(data):
    """Convertit les matrices NumPy en listes pour le JSON."""
    if isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, dict):
        return {key: numpy_to_python(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [numpy_to_python(item) for item in data]
    else:
        return data

def draw_skeleton(frame, raw_data):
    """Dessine les points de repere et les connexions sur l'image."""
    h, w, _ = frame.shape
    
    # Corps (Vert et Bleu)
    body = raw_data["body"]
    body_connections = [
        ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
        ("neck", "left_shoulder"), ("neck", "right_shoulder")
    ]
    for p1, p2 in body_connections:
        if np.any(body[p1]) and np.any(body[p2]):
            x1, y1 = int(body[p1][0] * w), int(body[p1][1] * h)
            x2, y2 = int(body[p2][0] * w), int(body[p2][1] * h)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.circle(frame, (x1, y1), 5, (0, 255, 0), -1)
            cv2.circle(frame, (x2, y2), 5, (0, 255, 0), -1)

    # Mains (Orange et Violet)
    hand_connections = [
        (0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8),
        (5,9), (9,10), (10,11), (11,12), (9,13), (13,14), (14,15),
        (15,16), (13,17), (17,18), (18,19), (19,20), (0,17)
    ]
    for hand_key, color in [("left_hand", (0, 165, 255)), ("right_hand", (255, 0, 255))]:
        hand = raw_data[hand_key]
        if np.any(hand):
            for p1, p2 in hand_connections:
                x1, y1 = int(hand[p1][0] * w), int(hand[p1][1] * h)
                x2, y2 = int(hand[p2][0] * w), int(hand[p2][1] * h)
                cv2.line(frame, (x1, y1), (x2, y2), color, 1)

    # Visage (Jaune)
    for part in ["left_eyebrow", "right_eyebrow", "mouth"]:
        face_part = raw_data["face"][part]
        if np.any(face_part):
            for i in range(len(face_part)):
                x, y = int(face_part[i][0] * w), int(face_part[i][1] * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)

def main():
    # ==========================================
    # A MODIFIER : METTEZ LE NOM DE VOTRE VIDEO
    # ==========================================
    VIDEO_PATH = "sign_video.mp4" 
    
    print(f"Ouverture de la video : {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        print(f"[ERREUR] Impossible de lire la video {VIDEO_PATH}.")
        print("Verifiez que le fichier est bien dans le meme dossier et que le nom est correct (avec l'extension .mp4, .avi, etc.).")
        return

    print("Initialisation des modeles MediaPipe...")
    detector = SkeletonDetector()
    normalizer = SkeletonNormalizer()
    
    # Recuperation du FPS de la video originale
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps):
        video_fps = 30.0
        
    frame_interval_ms = 1000 / video_fps
    
    recorded_frames = []
    frame_index = 0
    
    print(f"\n[INFO] Traitement de la video demarre (Vitesse: {video_fps} FPS).")
    print("[INFO] Appuyez sur 'Q' pour interrompre l'analyse et sauvegarder plus tot.")
    
    while cap.isOpened():
        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            print("\n[INFO] Fin de la video atteinte.")
            break
            
        # Creation d'un chronometre artificiel strictement croissant (Requis par MediaPipe LIVE_STREAM)
        current_timestamp_ms = int((frame_index * 1000) / video_fps)
        
        # 1. Analyse (On donne le timestamp de la video pour ne pas desynchroniser MediaPipe)
        raw_data = detector.process_frame(frame, timestamp_ms=current_timestamp_ms)
        
        # 2. Dessin pour la visualisation
        draw_skeleton(frame, raw_data)
        
        # 3. Normalisation et preparation pour JSON
        normalized_data = normalizer.normalize_frame(raw_data)
        json_ready_data = numpy_to_python(normalized_data)
        
        recorded_frames.append({
            "frame_index": frame_index,
            "timestamp_ms": current_timestamp_ms,
            "landmarks": json_ready_data
        })
        
        frame_index += 1
        
        # Affichage
        cv2.putText(frame, f"Traitement de la frame: {frame_index}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Analyse Video Externe", frame)
        
        # --- Gestion de la vitesse de lecture ---
        # On calcule le temps qu'a pris le traitement pour ne pas lire la video 
        # plus vite que la vitesse reelle (sinon MediaPipe pourrait rater des frames).
        process_time = (time.time() - start_time) * 1000
        wait_time = max(1, int(frame_interval_ms - process_time))
        
        if cv2.waitKey(wait_time) & 0xFF == ord('q'):
            print("\n[INFO] Traitement interrompu par l'utilisateur.")
            break

    cap.release()
    cv2.destroyAllWindows()
    
    # 4. Sauvegarde JSON
    if len(recorded_frames) > 0:
        # On genere un nom de fichier base sur la video originale
        output_filename = VIDEO_PATH.split('.')[0] + "_landmarks.json"
        
        print(f"Sauvegarde de {len(recorded_frames)} frames dans {output_filename}...")
        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(recorded_frames, f, indent=4)
            
        print("[SUCCES] Sauvegarde terminee avec succes !")
    else:
        print("[INFO] Aucune frame enregistree, fichier non cree.")

if __name__ == "__main__":
    main()