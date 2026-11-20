import cv2
import numpy as np
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class SkeletonDetector:

    BODY_LANDMARKS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    }

    NOSE = [1, 4, 5, 45, 275]
    LEFT_EYE = [33, 133, 159, 145]
    RIGHT_EYE = [362, 263, 386, 374]

    LEFT_EYEBROW = [70, 63, 105, 66, 107]
    RIGHT_EYEBROW = [336, 296, 334, 293, 300]

    MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

    IMPORTANT_BLENDSHAPES = [
        "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
        "browDownLeft", "browDownRight",
        "eyeBlinkLeft", "eyeBlinkRight",
        "eyeSquintLeft", "eyeSquintRight",
        "mouthSmileLeft", "mouthSmileRight",
        "mouthFrownLeft", "mouthFrownRight",
        "jawOpen", "mouthPucker", "mouthFunnel"
    ]

    def __init__(self):
        # Attributes for storing the most recent results
        self.current_pose = None
        self.current_hands = None
        self.current_face = None

        def pose_callback(result, output_image: mp.Image, timestamp_ms: int):
            self.current_pose = result
            
        def hand_callback(result, output_image: mp.Image, timestamp_ms: int):
            self.current_hands = result
            
        def face_callback(result, output_image: mp.Image, timestamp_ms: int):
            self.current_face = result

        base_opts = python.BaseOptions

        self.pose_landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base_opts(model_asset_path="models/pose_landmarker_full.task"),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_poses=1,
                result_callback=pose_callback
            )
        )

        self.hand_landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=base_opts(model_asset_path="models/hand_landmarker.task"),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_hands=2,
                result_callback=hand_callback
            )
        )

        self.face_landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base_opts(model_asset_path="models/face_landmarker.task"),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_faces=1,
                output_face_blendshapes=True,
                result_callback=face_callback
            )
        )
        
        self.body_order = [
            "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip"
        ]

    def process_frame(self, frame, timestamp_ms=None):
        # Dynamic time usage to avoid hardware desynchronization
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Asynchronous processing: returns immediately (Non-blocking)
        self.pose_landmarker.detect_async(mp_image, timestamp_ms)
        self.hand_landmarker.detect_async(mp_image, timestamp_ms)
        self.face_landmarker.detect_async(mp_image, timestamp_ms)

        # body
        body = {key: np.zeros(3, dtype=np.float32) for key in self.body_order}
        if self.current_pose and self.current_pose.pose_landmarks:
            landmarks = self.current_pose.pose_landmarks[0]
            ls = landmarks[11]
            rs = landmarks[12]
            body["neck"] = np.array([(ls.x + rs.x) / 2, (ls.y + rs.y) / 2, (ls.z + rs.z) / 2], dtype=np.float32)

            for name, idx in self.BODY_LANDMARKS.items():
                body[name] = np.array([landmarks[idx].x, landmarks[idx].y, landmarks[idx].z], dtype=np.float32)

        # Hands 
        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)
        
        if self.current_hands and self.current_hands.hand_landmarks:
            for hand_index, handedness in enumerate(self.current_hands.handedness):
                label = handedness[0].category_name
                lms = self.current_hands.hand_landmarks[hand_index]
                hand_data = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                if label == "Left":
                    left_hand = hand_data
                elif label == "Right":
                    right_hand = hand_data

        # face
        face = {
            "nose": np.zeros((len(self.NOSE), 3), dtype=np.float32),
            "left_eye": np.zeros((len(self.LEFT_EYE), 3), dtype=np.float32),
            "right_eye": np.zeros((len(self.RIGHT_EYE), 3), dtype=np.float32),
            "left_eyebrow": np.zeros((len(self.LEFT_EYEBROW), 3), dtype=np.float32),
            "right_eyebrow": np.zeros((len(self.RIGHT_EYEBROW), 3), dtype=np.float32),
            "mouth": np.zeros((len(self.MOUTH), 3), dtype=np.float32),
            "blendshapes": {name: 0.0 for name in self.IMPORTANT_BLENDSHAPES}
        }

        if self.current_face and self.current_face.face_landmarks:
            lms = self.current_face.face_landmarks[0]
            
            # Nouveaux points ajoutés
            face["nose"] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.NOSE], dtype=np.float32)
            face["left_eye"] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.LEFT_EYE], dtype=np.float32)
            face["right_eye"] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.RIGHT_EYE], dtype=np.float32)
            
            # Points existants
            face["left_eyebrow"] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.LEFT_EYEBROW], dtype=np.float32)
            face["right_eyebrow"] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.RIGHT_EYEBROW], dtype=np.float32)
            face["mouth"] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.MOUTH], dtype=np.float32)

            if self.current_face.face_blendshapes:
                for category in self.current_face.face_blendshapes[0]:
                    if category.category_name in self.IMPORTANT_BLENDSHAPES:
                        face["blendshapes"][category.category_name] = category.score

        return {
            "body": body,
            "left_hand": left_hand,
            "right_hand": right_hand,
            "face": face
        }

    def frame_to_vector(self, data):
        # Optimization: Direct concatenation of matrices
        vectors = [data["body"][name] for name in self.body_order]
        vectors.append(data["left_hand"].flatten())
        vectors.append(data["right_hand"].flatten())
        
        # Ajout des nouveaux tableaux du visage aplatis
        vectors.append(data["face"]["nose"].flatten())
        vectors.append(data["face"]["left_eye"].flatten())
        vectors.append(data["face"]["right_eye"].flatten())
        
        # Tableaux du visage existants
        vectors.append(data["face"]["left_eyebrow"].flatten())
        vectors.append(data["face"]["right_eyebrow"].flatten())
        vectors.append(data["face"]["mouth"].flatten())
        
        blendshapes_arr = np.array([data["face"]["blendshapes"][name] for name in self.IMPORTANT_BLENDSHAPES], dtype=np.float32)
        vectors.append(blendshapes_arr)
        
        return np.concatenate(vectors).astype(np.float32)



# MAIN LOOP WITH FPS CONTROL

if __name__ == "__main__":
    
    print("Chargement des modèles MediaPipe...")
    detector = SkeletonDetector()
    
    cap = cv2.VideoCapture(0)
    
    # Target FPS configuration
    TARGET_FPS = 30
    frame_interval = 1.0 / TARGET_FPS
    
    prev_time = time.time()
    
    print("Démarrage de la capture vidéo. Appuyez sur 'q' pour quitter.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Erreur de lecture de la caméra.")
            break
            
        current_time = time.time()
        
        # The processing is executed only if the elapsed time matches our target FPS.
        if (current_time - prev_time) >= frame_interval:
            prev_time = current_time
            
            # 1. image processing 
            data = detector.process_frame(frame)
            
            # 2. convert the processed data into a 1D vector
            vector = detector.frame_to_vector(data)
            
            # Debugging display on the image
            cv2.putText(frame, "FPS Cible: 30", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Taille du vecteur: {len(vector)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            
            cv2.imshow("Sign Language Tracker", frame)
        
        # The waitKey is placed outside the if condition to keep the interface responsive.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()