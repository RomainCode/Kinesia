"""Évaluation finale du Bi-GRU, Transformer ou SLR multi-flux sur les NPZ réservés au test."""
from pathlib import Path
from collections import Counter
from time import perf_counter
import csv
import argparse
import numpy as np
import tensorflow as tf
from train import SinusoidalPosition, SkeletalStream  # Enregistrement de la couche personnalisée Keras

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_LSFB'
from split_dataset import read_splits
PAD = -10.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('bigru', 'transformer', 'konstantinidis'), default='bigru')
    args = parser.parse_args()
    rows, WORDS = read_splits()
    MODEL = ROOT / 'models' / f'{args.model}_{len(WORDS)}.keras'
    saved_words = tuple(MODEL.with_suffix('.classes.txt').read_text(encoding='utf-8').splitlines())
    if saved_words != WORDS:
        raise ValueError('Ordre des classes incompatible avec le modèle.')
    test = [r for r in rows if r['split'] == 'test']
    sequences = []
    for r in test:
        with np.load(DATASET / r['path'], allow_pickle=False) as data:
            a, b = data['landmarks_q'], data['blendshapes_q']
            if a.ndim != 3 or a.shape[1:] != (85, 3) or not len(a) or b.shape != (len(a), 16) or a.dtype != np.int16 or b.dtype != np.int16:
                raise ValueError(f"NPZ invalide : {r['path']}")
            if not np.any(a):
                raise ValueError(f"Aucun landmark : {r['path']}")
            sequences.append(np.concatenate((a.reshape(len(a), 255), b), axis=1).astype(np.float32) / 10000)
    x = tf.keras.utils.pad_sequences(sequences, padding='post', dtype='float32', value=PAD)
    model = tf.keras.models.load_model(MODEL, compile=False)
    # Échauffement hors chronométrage ; une prédiction par vidéo.
    model(x[:1], training=False).numpy()
    matrix = np.zeros((len(WORDS), len(WORDS)), dtype=int)
    if model.output_shape[-1] != len(WORDS):
        raise ValueError("Nombre de classes incompatible.")
    times = []
    for r, seq in zip(test, sequences):
        start = perf_counter()
        probs = model(seq[None, ...], training=False).numpy()[0]
        times.append((perf_counter() - start) * 1000)
        actual = WORDS.index(r['label'])
        pred = int(np.argmax(probs))
        matrix[actual, pred] += 1
        status = 'OK' if actual == pred else 'ERREUR'
        scores = ' | '.join(f'{w}: {p:.1%}' for w, p in zip(WORDS, probs))
        print(f"{status} | {Path(r['path']).stem} | Réel : {WORDS[actual]} | Prédit : {WORDS[pred]} | {scores}")
    print('\n=== TEST FINAL ===')
    print(f'Accuracy : {matrix.trace()}/{len(test)} = {matrix.trace()/len(test):.2%}')
    print(f'Accuracy équilibrée : {np.mean(matrix.diagonal()/matrix.sum(axis=1)):.2%}')
    print('Ordre des classes :', WORDS)
    print('Matrice de confusion (lignes réelles, colonnes prédites) :\n', matrix)
    for i, word in enumerate(WORDS):
        print(f'{word} : {matrix[i,i]}/{matrix[i].sum()} = {matrix[i,i]/matrix[i].sum():.2%}')
    print(f'Temps moyen de prédiction : {np.mean(times):.2f} ms par vidéo')
    print('Temps hors extraction MediaPipe, chargement NPZ et chargement du modèle.')


if __name__ == '__main__':
    main()
