"""Répartition LSFB par signeur, quotas stricts, sans déplacer les NPZ."""
from pathlib import Path
import csv
import re
import random
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_LSFB'
SEED = 42


def test_target(n):
    return 10 if n < 150 else 20


def read_splits():
    with (DATASET / 'splits_12.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    words = tuple(sorted({r['label'] for r in rows}))
    if not words or len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Répartition vide ou chemins dupliqués.')
    if any(r['split'] not in ('train','val','test','excluded') for r in rows):
        raise ValueError('Ensemble inconnu.')
    groups = {s: {r['signer'] for r in rows if r['split']==s} for s in ('train','val','test')}
    if groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']:
        raise ValueError('Fuite entre signeurs.')
    for w in words:
        c = Counter(r['split'] for r in rows if r['label']==w)
        if c['test'] != test_target(sum(c.values())) or not 1 <= c['val'] <= 10 or not c['train']:
            raise ValueError(f'Quotas invalides : {w}, {c}')
    return rows, words


def main():
    output = DATASET / 'splits_12.csv'
    if output.exists():
        raise SystemExit(f'{output} existe déjà : répartition conservée.')
    rng = random.Random(SEED)
    groups = defaultdict(list)
    seen = set()
    with (DATASET / 'selection.csv').open(newline='', encoding='utf-8-sig') as f:
        selection = list(csv.DictReader(f))
    words = tuple(sorted({r['sign'].strip().upper() for r in selection}))
    for r in selection:
        w, ident = r['sign'].strip().upper(), r['id'].strip()
        p = DATASET / 'captures_npz' / w / (ident + '.npz')
        if p in seen:
            continue
        seen.add(p)
        match = re.search(r'_S(\d+)_', ident)
        if not match:
            raise ValueError(f'Signeur introuvable : {ident}')
        try:
            with np.load(p, allow_pickle=False) as data:
                a,b = data['landmarks_q'],data['blendshapes_q']
                if a.ndim != 3 or a.shape[1:] != (85,3) or not len(a) or b.shape != (len(a),16) or a.dtype != np.int16 or b.dtype != np.int16 or not np.any(a):
                    raise ValueError('NPZ invalide ou vide')
        except (OSError, ValueError, KeyError) as e:
            print(f'Ignoré : {p.name} ({e})')
            continue
        groups[int(match.group(1))].append((w,p))
    ids = sorted(groups)
    counts = np.array([[sum(w==word for w,p in groups[s]) for word in words] for s in ids], dtype=int)
    total = counts.sum(axis=0)
    target = np.array([test_target(n) for n in total])
    if np.any(total < target+2):
        raise SystemExit('Pas assez de NPZ valides pour chaque classe.')
    # Recherche reproductible : minimise les clips exclus, puis maximise la validation.
    best = None
    for _ in range(5000):
        order = rng.sample(range(len(ids)),len(ids))
        t = np.zeros(len(words),dtype=int)
        test = []
        for i in order:
            if np.any((t<target)&(counts[i]>0)):
                t += counts[i]; test.append(i)
            if np.all(t>=target): break
        if np.any(t<target) or np.any(total-t<2): continue
        remaining = [i for i in order if i not in test]
        for _ in range(3):
            v = np.zeros(len(words),dtype=int); val=[]
            for i in rng.sample(remaining,len(remaining)):
                if not np.any((v<10)&(counts[i]>0)): continue
                if np.any(total-t-v-counts[i]<1): continue
                v += counts[i]; val.append(i)
                if np.all(v>0):
                    excluded = int((t-target).sum()+np.maximum(v-10,0).sum())
                    missing = int(np.maximum(10-v,0).sum())
                    score = (excluded+missing, missing, excluded)
                    if best is None or score<best[0]: best=(score,test.copy(),val.copy())
                if np.all(v>=10): break
    if best is None:
        raise SystemExit('Aucune répartition trouvée avec les quotas et les signeurs distincts. Aucun CSV créé.')
    _, ti, vi = best
    test, val = {ids[i] for i in ti}, {ids[i] for i in vi}
    rows=[]
    for j,w in enumerate(words):
        tc=[(s,p) for s in sorted(test) for label,p in groups[s] if label==w]
        vc=[(s,p) for s in sorted(val) for label,p in groups[s] if label==w]
        chosen_t=set(rng.sample(tc,int(target[j])))
        chosen_v=set(rng.sample(vc,min(10,len(vc))))
        for s in ids:
            for label,p in groups[s]:
                if label!=w: continue
                split=('test' if (s,p) in chosen_t else 'excluded') if s in test else ('val' if (s,p) in chosen_v else 'excluded') if s in val else 'train'
                rows.append(dict(path=p.relative_to(DATASET).as_posix(),label=w,signer=s,split=split))
        print(w,dict(Counter(r['split'] for r in rows if r['label']==w)))
    print('Total :',dict(Counter(r['split'] for r in rows)))
    print('Signeurs test :',sorted(test),'| validation :',sorted(val))
    with output.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['path','label','signer','split']); writer.writeheader(); writer.writerows(rows)
    read_splits()
    print('Répartition enregistrée :',output)


if __name__=='__main__': main()
