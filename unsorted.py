"""CREMA-D: centering with clips that nobody has sorted by expression.

usage: python3 unsorted.py <features.npz> <results of run.py, same seed> <out.json> [seed]

Centering in run.py uses one example of every expression. It does not use the labels, but somebody
had to pick the examples. Here the mean comes from the middle frames of clips drawn at random from
the actor's other sentences:
    random_N   N clips, whatever they show
    single_6   six clips that all show one expression, which is drawn too
The population classifier is trained on images that were centered with sets of the same kind. Folds,
test images and the regularization are those of run.py. Ten draws for every actor and sentence.
Added after all results had been seen, without a prediction (PLAN_CREMAD.md, last section).
"""
import json
import os
import sys

import numpy as np
from joblib import Parallel, delayed

from run import Logistic, folds_by_person, load, logits, others, rows

path, main, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
KINDS, DRAWS = ('random_1', 'random_6', 'random_16', 'single_6'), 10
S = json.load(open(main))
assert S['seed'] == seed and S['features'] == os.path.basename(path)
o = load('cremad', path)
folds = folds_by_person(o.group, seed)


def draw(rng, kind, p, s):
    """mean of the middle frames of clips of person p that do not say sentence s"""
    t, n = others(o, p, s), int(kind.split('_')[1])
    if kind.startswith('single'):
        r = o.IDX[p, rng.integers(o.K), rng.choice(t, n, replace=False), o.mid]
    else:
        r = rng.choice(np.concatenate([o.IDX[p, e, t, o.mid] for e in range(o.K)]), n, replace=False)
    assert (r >= 0).all() and (o.P[r] == p).all() and (o.S[r] != s).all()
    return o.X[r].mean(0)


def one(k):
    te = folds[k]
    tr = np.setdiff1d(np.arange(o.N), te)
    i, q, y = rows(o, tr, o.all), rows(o, te, o.ends), o.E
    hits = {}
    for j, kind in enumerate(KINDS):
        rng = np.random.default_rng([seed, k, j])
        M = np.full((o.N, o.full.shape[1], o.X.shape[1]), np.nan)
        for p, s in zip(*np.where(o.full)):
            if p in tr:
                M[p, s] = draw(rng, kind, p, s)
        f = Logistic(o.X[i] - M[o.P[i], o.S[i]], y[i])(S['chosen'][k]['strength_centre_separate'])
        h = np.zeros(len(q))
        for p, s in np.unique(np.c_[o.P[q], o.S[q]], axis=0):
            at = np.where((o.P[q] == p) & (o.S[q] == s))[0]
            for _ in range(DRAWS):
                h[at] += logits(f, o.X[q[at]] - draw(rng, kind, p, s)).argmax(1) == y[q[at]]
        hits[kind] = h / DRAWS
    return o.P[q], hits


res = Parallel(n_jobs=int(os.environ.get('NJ', 5)))(delayed(one)(k) for k in range(len(folds)))
P = np.concatenate([r[0] for r in res])
per = {kind: [round(100 * float(np.concatenate([r[1][kind] for r in res])[P == p].mean()), 6) for p in range(o.N)] for kind in KINDS}
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
json.dump(dict(dataset='cremad', features=os.path.basename(path), seed=seed, people=o.N, n_test=len(P), draws=DRAWS, per_person=per), open(out, 'w'))
pop = np.array(S['per_person']['population'])
print(os.path.basename(path), seed, {kind: round(float(np.mean(np.array(v) - pop)), 2) for kind, v in per.items()}, flush=True)
