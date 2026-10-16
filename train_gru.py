"""
Reconnaissance de la Langue des Signes (LSFB) avec réseau MLP + GRU.
Inclut :
- Toutes les articulations du corps et du visage (33 repères pose dont les 11 points du visage)
- Toutes les articulations des deux mains (21 gauche + 21 droite) -> 225 caractéristiques par frame
- Découpage strict Train/Test sans fuite de données
- Augmentation de données 3D pour le Train (Time Warp, Rotation 3D, Échelle, Jittering)
- Paramètres CLI complets (--top_n, --max_samples, --augment_factor, etc.)
"""

import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Masking, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences


def random_rotation_matrix(max_angle_deg=5.0):
    """Génère une matrice de rotation 3D aléatoire faible."""
    angles = np.radians(np.random.uniform(-max_angle_deg, max_angle_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sz], [0, 1, 0], [-sz, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def resample_temporal(data, target_frames=None, warp_alpha=0.0):
    """Applique une distorsion temporelle (Time Warping) le long de la séquence."""
    T = data.shape[0]
    if T <= 1:
        return data
    if target_frames is None:
        target_frames = T
        
    orig_idx = np.linspace(0, 1, T)
    t = np.linspace(0, 1, target_frames)
    if warp_alpha > 0.0:
        alpha = np.random.uniform(-warp_alpha, warp_alpha)
        target_idx = np.clip(t + alpha * np.sin(np.pi * t), 0.0, 1.0)
    else:
        target_idx = t
        
    flat = data.reshape(T, -1)
    res = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for i in range(flat.shape[1]):
        res[:, i] = np.interp(target_idx, orig_idx, flat[:, i])
    return res.reshape((target_frames,) + data.shape[1:])


def augment_sequence(pose, left, right, noise_std=0.008, scale_range=(0.92, 1.08), rot_deg=5.0, time_warp=0.10):
    """Génère une variation réaliste d'une séquence complète (pose + deux mains)."""
    # 1. Time warping
    pose_aug = resample_temporal(pose, warp_alpha=time_warp)
    left_aug = resample_temporal(left, warp_alpha=time_warp)
    right_aug = resample_temporal(right, warp_alpha=time_warp)
    
    # 2. Rotation 3D
    if rot_deg > 0:
        R = random_rotation_matrix(rot_deg)
        pose_aug = (pose_aug @ R.T).astype(np.float32)
        left_aug = (left_aug @ R.T).astype(np.float32)
        right_aug = (right_aug @ R.T).astype(np.float32)
        
    # 3. Échelle
    if scale_range is not None:
        scale = float(np.random.uniform(scale_range[0], scale_range[1]))
        pose_aug = (pose_aug * scale).astype(np.float32)
        left_aug = (left_aug * scale).astype(np.float32)
        right_aug = (right_aug * scale).astype(np.float32)
        
    # 4. Bruit gaussien
    if noise_std > 0:
        pose_aug = pose_aug + np.random.normal(0, noise_std, pose_aug.shape).astype(np.float32)
        if np.any(left_aug != 0):
            left_aug = left_aug + np.random.normal(0, noise_std, left_aug.shape).astype(np.float32)
        if np.any(right_aug != 0):
            right_aug = right_aug + np.random.normal(0, noise_std, right_aug.shape).astype(np.float32)
            
    return pose_aug, left_aug, right_aug


def load_lsfb_data(
    dataset_dir="dataset",
    top_n_classes=10,
    max_samples_per_class=100,
    augment_factor=2,
    noise_std=0.008,
    rot_deg=5.0,
    time_warp=0.10,
    test_size=0.2,
    random_state=42
):
    print("=" * 65)
    print("CHARGEMENT DU DATASET LSFB (POSE COMPLETE + DEUX MAINS)")
    print("=" * 65)
    
    instances_path = os.path.join(dataset_dir, 'instances.csv')
    pose_dir = os.path.join(dataset_dir, 'poses_raw', 'pose')
    left_hand_dir = os.path.join(dataset_dir, 'poses_raw', 'left_hand')
    right_hand_dir = os.path.join(dataset_dir, 'poses_raw', 'right_hand')

    df = pd.read_csv(instances_path)
    
    available_pose = set([f.replace('.npy', '') for f in os.listdir(pose_dir) if f.endswith('.npy')]) if os.path.exists(pose_dir) else set()
    df_available = df[df['id'].isin(available_pose)]
    
    top_classes = df_available['sign'].value_counts().nlargest(top_n_classes).index.tolist()
    print(f"Classes sélectionnées ({top_n_classes}) : {top_classes}")
    
    df_filtered = df_available[df_available['sign'].isin(top_classes)]
    if max_samples_per_class is not None:
        df_filtered = df_filtered.groupby('sign').head(max_samples_per_class).reset_index(drop=True)
        
    print(f"Nombre total de vidéos sélectionnées : {len(df_filtered)}")
    
    train_df, test_df = train_test_split(
        df_filtered,
        test_size=test_size,
        random_state=random_state,
        stratify=df_filtered['sign']
    )
    print(f"Répartition brute : {len(train_df)} vidéos Train | {len(test_df)} vidéos Test")
    if augment_factor > 1:
        print(f"Facteur d'augmentation Train : x{augment_factor} (1 original + {augment_factor - 1} variations synthétiques)")
    else:
        print("Augmentation désactivée (échantillons originaux uniquement).")
        
    def process_split(df_subset, is_training=False):
        X, y = [], []
        desc = "Train (avec variations)" if is_training and augment_factor > 1 else "Test (originaux)"
        print(f"\nExtraction des séquences {desc}...")
        
        total_vids = len(df_subset)
        count = 0
        step_log = max(1, min(50, total_vids // 10))
        for idx, row in df_subset.iterrows():
            count += 1
            sign_id, label = row['id'], row['sign']
            
            p_path = os.path.join(pose_dir, f"{sign_id}.npy")
            l_path = os.path.join(left_hand_dir, f"{sign_id}.npy")
            r_path = os.path.join(right_hand_dir, f"{sign_id}.npy")
            
            if not os.path.exists(p_path):
                continue
                
            pose = np.nan_to_num(np.load(p_path)).astype(np.float32)
            if pose.shape[0] < 2:
                continue
                
            T = pose.shape[0]
            left = np.nan_to_num(np.load(l_path)).astype(np.float32) if os.path.exists(l_path) else np.zeros((T, 21, 3), dtype=np.float32)
            right = np.nan_to_num(np.load(r_path)).astype(np.float32) if os.path.exists(r_path) else np.zeros((T, 21, 3), dtype=np.float32)
            
            min_T = min(T, left.shape[0], right.shape[0])
            if min_T < 2:
                continue
                
            pose = pose[:min_T]
            left = left[:min_T]
            right = right[:min_T]
            
            # Normalisation spatiale par rapport au cou (milieu des épaules)
            neck = 0.5 * (pose[:, 11:12, :] + pose[:, 12:13, :])
            pose = pose - neck
            left = left - neck
            right = right - neck
            
            # Échantillon original
            feat_orig = np.concatenate([
                pose.reshape(min_T, -1),   # 33 * 3 = 99 (inclut les 11 repères du visage)
                left.reshape(min_T, -1),   # 21 * 3 = 63
                right.reshape(min_T, -1)   # 21 * 3 = 63
            ], axis=1)                     # Total: 225 features
            X.append(feat_orig)
            y.append(label)
            
            # Échantillons augmentés (uniquement pour le Train)
            if is_training and augment_factor > 1:
                for _ in range(augment_factor - 1):
                    p_aug, l_aug, r_aug = augment_sequence(
                        pose, left, right,
                        noise_std=noise_std,
                        rot_deg=rot_deg,
                        time_warp=time_warp
                    )
                    feat_aug = np.concatenate([
                        p_aug.reshape(min_T, -1),
                        l_aug.reshape(min_T, -1),
                        r_aug.reshape(min_T, -1)
                    ], axis=1)
                    X.append(feat_aug)
                    y.append(label)
                    
            if count % step_log == 0 or count == total_vids:
                pct = (count / total_vids) * 100.0
                print(f"  > [{pct:5.1f}%] {count}/{total_vids} vidéos chargées (Séquences générées : {len(y)})")
                
        return X, y

    X_train_raw, y_train_labels = process_split(train_df, is_training=True)
    X_test_raw, y_test_labels = process_split(test_df, is_training=False)
    
    encoder = LabelEncoder()
    encoder.fit(top_classes)
    y_train = to_categorical(encoder.transform(y_train_labels), num_classes=len(top_classes))
    y_test = to_categorical(encoder.transform(y_test_labels), num_classes=len(top_classes))
    
    print(f"\nDonnées prêtes :")
    print(f"  - Entraînement : {len(y_train)} séquences (originaux + variations aléatoires)")
    print(f"  - Test         : {len(y_test)} séquences (originaux non altérés)")
    
    return X_train_raw, y_train, X_test_raw, y_test, top_classes


def main():
    parser = argparse.ArgumentParser(description="Entraînement LSFB avec MLP + GRU (Bimanuel + Visage)")
    parser.add_argument("--top_n", type=int, default=10, help="Nombre de classes (signes) à entraîner (défaut: 10)")
    parser.add_argument("--max_samples", type=int, default=100, help="Max échantillons par classe (défaut: 100, mettre 0 pour tout)")
    parser.add_argument("--augment_factor", type=int, default=2, help="Facteur d'augmentation pour le set d'entraînement (défaut: 2)")
    parser.add_argument("--noise_std", type=float, default=0.008, help="Écart-type du bruit gaussien (défaut: 0.008)")
    parser.add_argument("--rot_deg", type=float, default=5.0, help="Angle de rotation 3D aléatoire en degrés (défaut: 5.0)")
    parser.add_argument("--time_warp", type=float, default=0.10, help="Intensité de variation temporelle (défaut: 0.10)")
    parser.add_argument("--max_frames", type=int, default=100, help="Longueur max des séquences avec padding (défaut: 100)")
    parser.add_argument("--epochs", type=int, default=30, help="Nombre d'époques d'entraînement (défaut: 30)")
    parser.add_argument("--batch_size", type=int, default=32, help="Taille des batchs (défaut: 32)")
    args = parser.parse_args()
    
    max_samples = None if args.max_samples <= 0 else args.max_samples
    
    # 1. Chargement des données
    X_train_raw, y_train, X_test_raw, y_test, class_names = load_lsfb_data(
        dataset_dir="dataset",
        top_n_classes=args.top_n,
        max_samples_per_class=max_samples,
        augment_factor=args.augment_factor,
        noise_std=args.noise_std,
        rot_deg=args.rot_deg,
        time_warp=args.time_warp
    )
    
    num_classes = len(class_names)
    
    # 2. Padding des séquences
    X_train = pad_sequences(X_train_raw, maxlen=args.max_frames, dtype='float32', padding='post', truncating='post')
    X_test = pad_sequences(X_test_raw, maxlen=args.max_frames, dtype='float32', padding='post', truncating='post')
    
    num_features = X_train.shape[-1]  # 225
    print(f"\nForme Train : {X_train.shape} | Forme Test : {X_test.shape} (Features = {num_features})")
    
    # 3. Construction du modèle MLP + GRU
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(args.max_frames, num_features)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        GRU(64, return_sequences=False),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    
    # 4. Entraînement
    print("\nDébut de l'entraînement MLP + GRU...")
    history = model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # 5. Évaluation
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"\nPrécision sur les données de test : {accuracy * 100:.2f}%")
    
    model_path = "lsfb_gru_model.keras"
    model.save(model_path)
    print(f"Modèle sauvegardé sous '{model_path}'")


if __name__ == "__main__":
    main()
