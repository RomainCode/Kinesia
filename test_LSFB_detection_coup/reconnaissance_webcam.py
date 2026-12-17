"""Reconnaissance webcam de signes isolés, segmentation causale par énergie 2D."""
import argparse
from collections import deque
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tensorflow as tf
from train import SinusoidalPosition, SkeletalStream
from extract_dataset import build_landmark_sample, extract_blendshapes, quantize_int16

ROOT = Path(__file__).resolve().parent
TIPS = [4, 8, 12, 16, 20]


def tracks(result):
    out = []
    for hand, wrist in [(result.left_hand_landmarks, 15), (result.right_hand_landmarks, 16)]:
        if hand and len(hand) >= 21:
            xy = np.array([(p.x, p.y) for p in hand[:21]])
            out.append((xy[0], xy[TIPS].mean(axis=0), 'hand'))
        elif result.pose_landmarks and len(result.pose_landmarks) > wrist:
            p = result.pose_landmarks[wrist]
            xy = np.array([p.x, p.y])
            out.append((xy, xy, 'pose'))
        else:
            out.append(None)
    return out


def energy(prev, curr, dt):
    values = []
    if prev is None or not 0 < dt <= .25:
        return None
    for a, b in zip(prev, curr):
        if a is None or b is None or a[2] != b[2]:
            continue
        vw = np.linalg.norm(b[0]-a[0])/dt
        vf = np.linalg.norm(b[1]-a[1])/dt
        e = .5*(vw**2 + .3*vf**2)
        if np.isfinite(e):
            values.append(e)
    return max(values) if values else None


def features(result):
    sample = build_landmark_sample(result)
    b = extract_blendshapes(result)
    a = quantize_int16(sample[1]) if sample is not None else np.zeros((85,3), np.int16)
    b = quantize_int16(b) if b is not None else np.zeros(16, np.int16)
    return np.concatenate((a.ravel(), b)).astype(np.float32)/10000


def resample(frames, fps):
    t = np.array([f[0] for f in frames]); x = np.stack([f[1] for f in frames])
    if fps <= 0 or len(t)<2:
        return x
    # Plus proche voisin : pas de création de points intermédiaires ni de faux points détectés.
    grid = t[0] + np.arange(round((t[-1]-t[0])*fps)+1)/fps
    right = np.clip(np.searchsorted(t, grid), 0, len(t)-1)
    left = np.maximum(right-1, 0)
    idx = np.where(abs(grid-t[left]) <= abs(grid-t[right]), left, right)
    return x[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['bigru','transformer','konstantinidis'], default='transformer')
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--classes', type=int, default=12)
    p.add_argument('--start-energy', type=float, default=.20)
    p.add_argument('--stop-energy', type=float, default=.06)
    p.add_argument('--start-hold', type=float, default=.08)
    p.add_argument('--stop-hold', type=float, default=.30)
    p.add_argument('--min-duration', type=float, default=.18)
    p.add_argument('--max-duration', type=float, default=3.)
    p.add_argument('--target-fps', type=float, default=50., help='0 : aucune adaptation temporelle')
    p.add_argument('--confidence', type=float, default=.60)
    args = p.parse_args()
    if not (0 <= args.stop_energy < args.start_energy and 0 <= args.confidence <= 1 and 0 < args.min_duration < args.max_duration and args.target_fps >= 0 and args.start_hold >= 0 and args.stop_hold > 0):
        p.error('Parametres invalides')
    path = ROOT/'models'/f'{args.model}_{args.classes}.keras'
    words = path.with_suffix('.classes.txt').read_text(encoding='utf-8').splitlines()
    model = tf.keras.models.load_model(path, compile=False)
    if model.input_shape[-1] != 271 or model.output_shape[-1] != len(words) or len(words) != args.classes:
        raise ValueError('Modele ou classes incompatibles')
    model(np.zeros((1,20,271),np.float32),training=False)
    opts = vision.HolisticLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(ROOT/'models'/'holistic_landmarker.task')), running_mode=vision.RunningMode.VIDEO, min_face_detection_confidence=.5,min_face_landmarks_confidence=.5,min_pose_detection_confidence=.5,min_pose_landmarks_confidence=.5,min_hand_landmarks_confidence=.5,output_face_blendshapes=True,output_segmentation_mask=False)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release(); raise OSError('Camera inaccessible')
    pre = deque(); active = None; high = low = onset = None
    prev = None; prev_t = None; smooth = 0.; last_ts = -1; origin = perf_counter()
    label = 'Aucun signe'; history = deque(maxlen=6); fps = 0.; ready = False; quiet = None
    try:
        with vision.HolisticLandmarker.create_from_options(opts) as detector:
            while True:
                ok, frame = cap.read()
                if not ok: break
                t = perf_counter(); dt = t-prev_t if prev_t is not None else 0.
                if dt>0: fps = .9*fps+.1/dt if fps else 1/dt
                ts = max(last_ts+1, int((t-origin)*1000)); last_ts = ts
                rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts)
                curr = tracks(result); e = energy(prev,curr,dt); prev,prev_t = curr,t
                feat = features(result); item = (t,feat)
                if e is not None:
                    alpha = 1-np.exp(-dt/.08); smooth += alpha*(e-smooth)
                else:
                    smooth = 0.; active = None; high = low = quiet = None; ready = False; pre.clear()
                pre.append(item)
                while pre and t-pre[0][0] > .25: pre.popleft()
                if e is not None and active is None:
                    if not ready:
                        quiet = (quiet if quiet is not None else t) if smooth <= args.stop_energy else None
                        if quiet is not None and t-quiet >= args.stop_hold: ready = True
                    elif smooth >= args.start_energy:
                        high = t if high is None else high
                        if t-high >= args.start_hold:
                            onset = high; active = list(pre); low = None; high = None
                    else: high = None
                elif e is not None and active is not None:
                    active.append(item)
                    low = (t if low is None else low) if smooth <= args.stop_energy else None
                    ended = low is not None and t-low >= args.stop_hold
                    timeout = t-onset >= args.max_duration
                    if ended or timeout:
                        end = low if ended else t
                        clip = [f for f in active if f[0] <= end+.08]
                        if end-onset >= args.min_duration and len(clip)>=3 and any(np.any(f[1][:255]) for f in clip):
                            x = resample(clip,args.target_fps)
                            start = perf_counter(); probs = model(x[None],training=False).numpy()[0]; ms = (perf_counter()-start)*1000
                            i = int(np.argmax(probs)); score = float(probs[i]); word = words[i]
                            label = f'{word} {score:.0%}' if score >= args.confidence else f'Incertain ({word} {score:.0%})'
                            if score >= args.confidence: history.append(word)
                            print(f'{label} | {len(clip)} frames -> {len(x)} | {ms:.1f} ms',flush=True)
                        active = None; high = low = quiet = None; ready = False; pre.clear()
                        # Ne pas calculer une vitesse sur la pause d'inference.
                        prev = None; prev_t = None
                display = cv2.flip(frame,1)
                for hand in (result.left_hand_landmarks,result.right_hand_landmarks):
                    for point in hand or []:
                        h,w = display.shape[:2]; cv2.circle(display,(int((1-point.x)*(w-1)),int(point.y*(h-1))),3,(0,255,0),-1)
                state = 'SIGNE EN COURS' if active is not None else ('PRET' if ready else 'ATTENTE IMMOBILITE')
                for j,s in enumerate([f'{state} | FPS {fps:.1f} | E {smooth:.3f}',label,' '.join(history),'Q: quitter | R: reset']):
                    cv2.putText(display,s,(10,28+30*j),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(display,s,(10,28+30*j),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('Reconnaissance LSFB',display)
                key = cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key == ord('r'):
                    active = None; high = low = quiet = None; ready = False; pre.clear(); history.clear(); label = 'Aucun signe'
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
