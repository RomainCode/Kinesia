import cv2
import time
import json
import numpy as np

# Importation de vos classes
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
    
    # 1. Dessiner le corps (Vert et Bleu)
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

    # 2. Dessiner les mains (Main gauche=Orange, Main droite=Violet)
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
                cv2.circle(frame, (x1, y1), 3, color, -1)
                cv2.circle(frame, (x2, y2), 3, color, -1)

    # 3. Dessiner le visage (Jaune)
    for part in ["left_eyebrow", "right_eyebrow", "mouth"]:
        face_part = raw_data["face"][part]
        if np.any(face_part):
            for i in range(len(face_part)):
                x, y = int(face_part[i][0] * w), int(face_part[i][1] * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)


def main():
    print("Initialisation des modeles MediaPipe...")
    detector = SkeletonDetector()
    normalizer = SkeletonNormalizer()
    
    cap = cv2.VideoCapture(0)
    
    # Parametres
    TARGET_FPS = 30
    frame_interval = 1.0 / TARGET_FPS
    prev_time = time.time()
    
    recorded_frames = []
    frame_index = 0
    is_recording = False  # L'enregistrement est sur PAUSE par defaut
    
    print("\n[INFO] Webcam activee.")
    print("[INFO] Appuyez sur 'A' pour DEMARRER l'enregistrement.")
    print("[INFO] Appuyez sur 'Q' pour QUITTER et sauvegarder.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Erreur de webcam.")
            break
            
        current_time = time.time()
        
        # Filtre a 30 FPS
        if (current_time - prev_time) >= frame_interval:
            prev_time = current_time
            
            # 1. Extraction et Dessin (Toujours actif pour voir la webcam)
            raw_data = detector.process_frame(frame)
            draw_skeleton(frame, raw_data)
            
            # 2. Enregistrement (Seulement si is_recording est Vrai)
            if is_recording:
                normalized_data = normalizer.normalize_frame(raw_data)
                json_ready_data = numpy_to_python(normalized_data)
                
                recorded_frames.append({
                    "frame_index": frame_index,
                    "timestamp_ms": int(current_time * 1000),
                    "landmarks": json_ready_data
                })
                frame_index += 1
                
                # Interface visuelle (ENREGISTREMENT)
                cv2.putText(frame, "[REC] Enregistrement en cours...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"Frames: {frame_index}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, "Appuyez sur 'Q' pour arreter", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                # Interface visuelle (ATTENTE)
                cv2.putText(frame, "Mode ATTENTE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                cv2.putText(frame, "Placez-vous et appuyez sur 'A'", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Enregistrement Dataset", frame)
            
        # Gestion des touches clavier
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('a') and not is_recording:
            print("\n[REC] DEMARRAGE DE L'ENREGISTREMENT !")
            is_recording = True
            
        elif key == ord('q'):
            print("\nArret du programme...")
            break

    cap.release()
    cv2.destroyAllWindows()
    
    # 3. Sauvegarde (Seulement si des frames ont ete enregistrees)
    if len(recorded_frames) > 0:
        output_filename = "sign_language_record.json"
        print(f"Sauvegarde de {len(recorded_frames)} frames dans {output_filename}...")
        
        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(recorded_frames, f, indent=4)
            
        print("[SUCCES] Sauvegarde terminee avec succes !")
    else:
        print("[INFO] Aucune frame enregistree, fichier non cree.")

if __name__ == "__main__":
    main()