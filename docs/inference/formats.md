# Formats dict et JSON

Chaque module de **LSF-prog** retourne un dictionnaire Python (`dict`) lorsqu'il est appelé comme librairie et exporte exactement la même structure au format `.json`.

---

## 1. Format de `extract.py` (coordonnées géométriques)

Retourné par `extract.extract_coordinates(...)` :

```json
{
  "video_info": {
    "file_name": "bonjour-3.mp4",
    "file_path": "C:\\Users\\romai\\Documents\\LSF-prog\\bonjour-3.mp4",
    "fps": 25.0,
    "total_frames": 324,
    "duration_sec": 12.96,
    "resolution": { "width": 640, "height": 480 }
  },
  "kinematic_tracks": {
    "wrist_R": [[0.42, 0.61, -0.05], "..."],
    "wrist_L": [null, "..."],
    "fingers_R": [[0.45, 0.55, -0.08], "..."],
    "fingers_L": [null, "..."],
    "shoulders_y": [0.41, 0.41, "..."],
    "is_blank": [false, false, "..."]
  },
  "features_225": [
    [0.0, 0.0, 0.0, "... (225 valeurs flottantes par frame)"]
  ]
}
```

---

## 2. Format de `segment.py` (segmentation temporelle)

Retourné par `segment.segment_video(...)` :

```json
{
  "video_info": {
    "file_name": "bonjour-3.mp4",
    "file_path": "C:\\Users\\romai\\Documents\\LSF-prog\\bonjour-3.mp4",
    "fps": 25.0,
    "total_frames": 324,
    "duration_sec": 12.96,
    "resolution": { "width": 640, "height": 480 }
  },
  "summary": {
    "total_signs": 12,
    "total_signing_sec": 4.2,
    "signing_ratio": 0.3241,
    "total_resting_sec": 7.12,
    "resting_ratio": 0.5494,
    "mean_sign_duration_sec": 0.35
  },
  "parameters": {
    "min_sign_sec": 0.3032,
    "prominence": 0.0616,
    "velocity_thresh": 0.4784,
    "signing_space_margin": 0.176,
    "gap_max_sec": 0.2941,
    "valley_rel_depth": 0.496,
    "enable_sub_split": true,
    "min_peak_thresh": 0.2372,
    "min_split_ratio": 1.6121,
    "epenthesis_trim_ratio": 0.2542,
    "curvature_weight": 0.3956
  },
  "signs": [
    {
      "sign_id": 1,
      "start_frame": 18,
      "end_frame": 31,
      "start_time": 0.72,
      "end_time": 1.24,
      "duration": 0.52,
      "avg_energy": 1.1,
      "peak_energy": 2.34,
      "dominant_hand": "right"
    }
  ],
  "resting_intervals": [
    {
      "rest_id": 1,
      "start_frame": 0,
      "end_frame": 18,
      "start_time": 0.0,
      "end_time": 0.72,
      "duration": 0.72
    }
  ]
}
```

---

## 3. Format de `predict.py` (prédictions de signes)

Retourné par `predict.predict_signs(...)` :

```json
{
  "video_info": {
    "file_name": "bonjour-3.mp4",
    "file_path": "C:\\Users\\romai\\Documents\\LSF-prog\\bonjour-3.mp4",
    "fps": 25.0,
    "total_frames": 324,
    "duration_sec": 12.96,
    "resolution": { "width": 640, "height": 480 }
  },
  "model_info": {
    "model_key": "multistream",
    "model_name": "lsfb_multistream_both_hands_model.keras",
    "model_path": "test_LSFB/lsfb_multistream_both_hands_model.keras",
    "architecture": "multistream_12_both_hands",
    "vocabulary_size": 200
  },
  "summary": {
    "total_signs_predicted": 12,
    "padding_frames": 5,
    "top_k": 3,
    "mean_top1_confidence": 0.2112
  },
  "predictions": [
    {
      "sign_id": 1,
      "start_frame": 18,
      "end_frame": 31,
      "padded_start_frame": 13,
      "padded_end_frame": 36,
      "start_time": 0.72,
      "end_time": 1.24,
      "duration": 0.52,
      "dominant_hand": "right",
      "avg_energy": 1.1,
      "top_predictions": [
        {
          "rank": 1,
          "sign": "GRAND.HAUTEUR",
          "class_id": 93,
          "confidence": 0.2044,
          "confidence_pct": 20.44
        }
      ]
    }
  ]
}
```
