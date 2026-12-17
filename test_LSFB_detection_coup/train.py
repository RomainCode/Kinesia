"""Entraînement Bi-GRU, Transformer ou SLR multi-flux inspiré de Konstantinidis sur les NPZ LSFB. Le test final reste intact."""
from pathlib import Path
import csv
import argparse
from collections import Counter
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_LSFB'
from split_dataset import read_splits
WORDS = ()
SEED = 42
EPOCHS = 60
BATCH_SIZE = 16
PAD = -10.0  # hors plage des coordonnées int16 déquantifiées


def load_split(rows, split):
    sequences, labels = [], []
    for row in rows:
        if row['split'] != split:
            continue
        with np.load(DATASET / row['path'], allow_pickle=False) as data:
            a, b = data['landmarks_q'], data['blendshapes_q']
            if a.ndim != 3 or a.shape[1:] != (85, 3) or not len(a) or b.shape != (len(a), 16) or a.dtype != np.int16 or b.dtype != np.int16:
                raise ValueError(f"NPZ invalide : {row['path']}")
            x = np.concatenate((a.reshape(len(a), 255), b), axis=1).astype(np.float32) / 10000
        if not np.any(a):
            raise ValueError(f"Aucun landmark : {row['path']}")
        sequences.append(x)
        labels.append(WORDS.index(row['label']))
    if not sequences or set(labels) != set(range(len(WORDS))):
        raise ValueError(f'Classes manquantes : {split}')
    x = tf.keras.utils.pad_sequences(sequences, padding='post', dtype='float32', value=PAD)
    return x, np.asarray(labels, dtype=np.int32)


@tf.keras.utils.register_keras_serializable(package="LSFB")
class SinusoidalPosition(tf.keras.layers.Layer):
    def call(self, x):
        length = tf.shape(x)[1]
        dim = tf.shape(x)[2]
        pos = tf.cast(tf.range(length)[:, None], x.dtype)
        idx = tf.range(dim)[None, :]
        exponent = tf.cast(2 * (idx // 2), x.dtype) / tf.cast(dim, x.dtype)
        angles = pos / tf.pow(tf.cast(10000.0, x.dtype), exponent)
        encoding = tf.where(idx % 2 == 0, tf.sin(angles), tf.cos(angles))
        return x + encoding[None, :, :]


@tf.keras.utils.register_keras_serializable(package="LSFB")
class SkeletalStream(tf.keras.layers.Layer):
    """Flux anatomiques et géométrie XY (les profondeurs ne sont pas homogènes)."""
    def __init__(self, stream, **kwargs):
        super().__init__(**kwargs)
        self.stream = stream

    def get_config(self):
        return {**super().get_config(), 'stream': self.stream}

    def call(self, x):
        valid = tf.reduce_any(tf.not_equal(x, PAD), axis=-1, keepdims=True)
        x = tf.where(valid, x, 0.0)
        p = tf.reshape(x[..., :255], tf.concat([tf.shape(x)[:2], [85, 3]], 0))
        if self.stream == 'body':
            y = x[..., :24]
        elif self.stream == 'face':
            y = x[..., 150:]
        elif self.stream in ('left', 'right'):
            start = 8 if self.stream == 'left' else 29
            h = p[..., start:start+21, :]
            present = tf.reduce_any(h != 0, axis=-1, keepdims=True)
            wrist = h[..., :1, :]
            relative = tf.where(present & present[..., :1, :], h-wrist, 0.0)
            y = tf.concat([tf.reshape(relative, tf.concat([tf.shape(x)[:2], [63]], 0)), h[..., 0, :]], -1)
        else:
            # Distances point-point et point-droite, avec indicateurs de validité.
            xy = p[..., :2]
            present = tf.reduce_any(p != 0, axis=-1)
            features = []
            pairs = [(4,5),(4,50),(5,50),(4,67),(5,67),(4,0),(5,1)]
            for start in (8,29):
                pairs += [(start,start+i) for i in (4,8,12,16,20)]
                pairs += [(start+4,start+i) for i in (8,12,16,20)]
            for a,b in pairs:
                ok = present[...,a] & present[...,b]
                d = tf.norm(xy[...,a,:]-xy[...,b,:], axis=-1)
                features.extend([tf.where(ok,d,0.0),tf.cast(ok,x.dtype)])
            for a,b,c in [(4,0,1),(5,0,1),(4,0,2),(5,1,3),(4,50,67),(5,50,67)]:
                u = xy[...,c,:]-xy[...,b,:]
                v = xy[...,a,:]-xy[...,b,:]
                norm = tf.norm(u,axis=-1)
                ok = present[...,a] & present[...,b] & present[...,c] & (norm>1e-6)
                d = tf.math.divide_no_nan(tf.abs(u[...,0]*v[...,1]-u[...,1]*v[...,0]),norm)
                features.extend([tf.where(ok,d,0.0),tf.cast(ok,x.dtype)])
            y = tf.stack(features,axis=-1)
        return tf.where(valid,y,tf.cast(PAD,x.dtype))

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], {'body':24,'face':121,'left':66,'right':66,'geometry':62}[self.stream])


def build_konstantinidis():
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(None,271))
    predictions = []
    for stream in ('body','left','right','face','geometry'):
        x = SkeletalStream(stream, name=stream)(inputs)
        x = layers.Masking(mask_value=PAD)(x)
        x = layers.LSTM(32, name=f'lstm_{stream}')(x)
        x = layers.Dropout(0.2)(x)
        predictions.append(layers.Dense(len(WORDS), activation='softmax', name=f'probs_{stream}')(x))
    outputs = layers.Average(name='late_fusion')(predictions)
    return tf.keras.Model(inputs, outputs, name='konstantinidis_adapted')


def build_model(name):
    if name == 'konstantinidis':
        return build_konstantinidis()
    if name == 'bigru':
        return tf.keras.Sequential([
            tf.keras.Input(shape=(None, 271)),
            tf.keras.layers.Masking(mask_value=PAD),
            tf.keras.layers.Bidirectional(tf.keras.layers.GRU(32)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(len(WORDS), activation='softmax'),
        ])
    layers = tf.keras.layers
    ops = tf.keras.ops
    inputs = tf.keras.Input(shape=(None, 271))
    # Les vraies images, même entièrement nulles, restent valides.
    valid = ops.any(ops.not_equal(inputs, PAD), axis=-1)
    clean = ops.where(ops.expand_dims(valid, -1), inputs, 0.0)
    x = layers.Dense(64)(clean)
    x = SinusoidalPosition()(x)
    # Les clés de padding ne participent pas à l'attention.
    attention = layers.MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.2)(
        x, x, attention_mask=ops.expand_dims(valid, 1))
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, layers.Dropout(0.2)(attention)]))
    ff = layers.Dense(128, activation='relu')(x)
    ff = layers.Dense(64)(layers.Dropout(0.2)(ff))
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, layers.Dropout(0.2)(ff)]))
    x = layers.GlobalAveragePooling1D()(x, mask=valid)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(WORDS), activation='softmax')(x)
    return tf.keras.Model(inputs, outputs, name='transformer')


def main():
    global WORDS
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('bigru', 'transformer', 'konstantinidis'), default='bigru')
    parser.add_argument('--force', action='store_true', help='Autoriser le remplacement du modèle existant')
    args = parser.parse_args()
    rows, WORDS = read_splits()
    OUTPUT = ROOT / 'models' / f'{args.model}_{len(WORDS)}.keras'
    if OUTPUT.exists() and not args.force:
        raise SystemExit(f'Modèle déjà présent : {OUTPUT}. Utiliser --force pour le remplacer.')
    tf.keras.utils.set_random_seed(SEED)
    x_train, y_train = load_split(rows, 'train')
    x_val, y_val = load_split(rows, 'val')
    counts = np.bincount(y_train, minlength=len(WORDS))
    weights = {i: float(len(y_train)/(len(WORDS)*n)) for i,n in enumerate(counts)}
    print('Train :', x_train.shape, '| Validation :', x_val.shape)
    print('Poids des classes :', dict(zip(WORDS, weights.values())))
    model = build_model(args.model)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(x_train, y_train, validation_data=(x_val,y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, class_weight=weights, callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)], verbose=2)
    probs = model.predict(x_val, verbose=0)
    pred = probs.argmax(axis=1)
    matrix = tf.math.confusion_matrix(y_val, pred, num_classes=len(WORDS)).numpy()
    print('Validation :', float(np.mean(pred == y_val)))
    print('Validation équilibrée :', float(np.mean(matrix.diagonal() / matrix.sum(axis=1))))
    print('Ordre des classes :', WORDS)
    print('Matrice de confusion (lignes réelles, colonnes prédites) :\n', matrix)
    for i, word in enumerate(WORDS):
        print(f'{word} : {matrix[i,i]}/{matrix[i].sum()}')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT)
    OUTPUT.with_suffix('.classes.txt').write_text("\n".join(WORDS)+"\n", encoding="utf-8")
    print('Modèle enregistré :', OUTPUT)
    print('Test final non utilisé.')


if __name__ == '__main__':
    main()
