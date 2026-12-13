import numpy as np

class SkeletonNormalizer:
    """
    Normalizes the skeleton coordinates to make them invariant to the person's
    position and distance relative to the camera.
    """

    BODY_ORDER = [
        "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip"
    ]
    
    @staticmethod
    def calculate_scale(body):
        """Calculates the scale based on the distance between the shoulders."""
        left_shoulder = body["left_shoulder"]
        right_shoulder = body["right_shoulder"]
        
        shoulder_distance = np.linalg.norm(left_shoulder - right_shoulder)
        
        # Protection against division by zero
        if shoulder_distance < 1e-6:
            return 1.0
        return float(shoulder_distance)

    def normalize_frame(self, data):
        """
        Centers the skeleton on the neck (origin 0,0,0) and scales it.
        Ignores undetected parts (which are [0, 0, 0]).
        """
        body = data["body"]
        neck = body["neck"]

        # If the neck is not detected, we cannot normalize the skeleton.
        if np.all(neck == 0.0):
            return data
            
        scale = self.calculate_scale(body)

        # Normalize body coordinates, while keeping undetected parts at [0, 0, 0]
        normalized_body = {
            name: (body[name] - neck) / scale if np.any(body[name]) else body[name] 
            for name in self.BODY_ORDER
        }

        # Normalize hands coordinates, while keeping undetected parts at [0, 0, 0]
        
        left_hand = (data["left_hand"] - neck) / scale if np.any(data["left_hand"]) else data["left_hand"]
        right_hand = (data["right_hand"] - neck) / scale if np.any(data["right_hand"]) else data["right_hand"]
        
        # Normalize face coordinates, while keeping undetected parts at [0, 0, 0]
        nose = (data["face"]["nose"] - neck) / scale if np.any(data["face"]["nose"]) else data["face"]["nose"]
        left_eye = (data["face"]["left_eye"] - neck) / scale if np.any(data["face"]["left_eye"]) else data["face"]["left_eye"]
        right_eye = (data["face"]["right_eye"] - neck) / scale if np.any(data["face"]["right_eye"]) else data["face"]["right_eye"]
        
        # Normalize eyebrows and mouth coordinates, while keeping undetected parts at [0, 0, 0]
        left_eyebrow = (data["face"]["left_eyebrow"] - neck) / scale if np.any(data["face"]["left_eyebrow"]) else data["face"]["left_eyebrow"]
        right_eyebrow = (data["face"]["right_eyebrow"] - neck) / scale if np.any(data["face"]["right_eyebrow"]) else data["face"]["right_eyebrow"]
        mouth = (data["face"]["mouth"] - neck) / scale if np.any(data["face"]["mouth"]) else data["face"]["mouth"]

        return {
            "body": normalized_body,
            "left_hand": left_hand,
            "right_hand": right_hand,
            "face": {
                "nose": nose,
                "left_eye": left_eye,
                "right_eye": right_eye,
                "left_eyebrow": left_eyebrow,
                "right_eyebrow": right_eyebrow,
                "mouth": mouth,
                "blendshapes": data["face"]["blendshapes"]  # Blendshapes are not normalized as they are already scale-invariant
            },
            "normalization": {
                "origin": "neck",
                "scale": scale
            }
        }