#!/usr/bin/env python3
"""CREMA-D: does centering need a mix of expressions, or only the same mix for everybody?

usage: python3 mix_check.py <features.npz> <results of run.py, same seed> <out.json> [seed]

As in unsorted.py, the mean comes from the middle frames of six clips of the actor's other sentences.
    neutral_6    six neutral clips, for the training people and for the new person
    pool_17      training people: six clips from all their clips, where every expression is equally
                 frequent; new person: the same (17% neutral), the same test as random_6 of unsorted.py
    pool_50, pool_70, pool_90
                 the same training people and the same classifier, but each of the new person's six clips
                 is neutral with this probability (in percent) and otherwise any of the other clips
Folds, test images and the regularization are those of run.py. Ten draws for every actor and sentence.
Added after all results had been seen, without a prediction (PLAN_CREMAD.md, note 16).
"""
import json
import os
import sys

import numpy as np
from joblib import Parallel, delayed

from run import Logistic, folds_by_person, load, logits, others, rows

path, main, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SHARES, DRAWS, N = (17, 50, 70, 90), 10, 6
S = json.load(open(main))
assert S['seed'] == seed and S['features'] == os.path.basename(path)
o = load('cremad', path)
NEU = o.expr.index('NEU')
folds = folds_by_person(o.group, seed)


def draw(rng, share, p, s):
    """mean of the middle frames of six clips of person p that do not say sentence s"""
    t = others(o, p, s)
    pick = lambda es, n: rng.choice(np.concatenate([o.IDX[p, e, t, o.mid] for e in es]), n, replace=False)
    if share == 17:
        r = pick(range(o.K), N)
    else:                                                  # the number of neutral clips first, so that the share is exact
        n = rng.binomial(N, share / 100)
        r = np.r_[pick([NEU], n), pick([e for e in range(o.K) if e != NEU], N - n)]
    assert (r >= 0).all() and (o.P[r] == p).all() and (o.S[r] != s).all()
    return o.X[r].mean(0)


def one(k):
    te = folds[k]
    tr = np.setdiff1d(np.arange(o.N), te)
    i, q, y = rows(o, tr, o.all), rows(o, te, o.ends), o.E
    hits = {}
    for train, tests in ((100, (100,)), (17, SHARES)):
        rng = np.random.default_rng([seed, k, train])
        M = np.full((o.N, o.full.shape[1], o.X.shape[1]), np.nan)
        for p, s in zip(*np.where(o.full)):
            if p in tr:
                M[p, s] = draw(rng, train, p, s)
        f = Logistic(o.X[i] - M[o.P[i], o.S[i]], y[i])(S['chosen'][k]['strength_centre_separate'])
        for share in tests:
            h = np.zeros(len(q))
            for p, s in np.unique(np.c_[o.P[q], o.S[q]], axis=0):
                at = np.where((o.P[q] == p) & (o.S[q] == s))[0]
                for _ in range(DRAWS):
                    h[at] += logits(f, o.X[q[at]] - draw(rng, share, p, s)).argmax(1) == y[q[at]]
            hits['neutral_6' if share == 100 else f'pool_{share}'] = h / DRAWS
    return o.P[q], hits


res = Parallel(n_jobs=int(os.environ.get('NJ', 5)))(delayed(one)(k) for k in range(len(folds)))
P = np.concatenate([r[0] for r in res])
per = {kind: [round(100 * float(np.concatenate([r[1][kind] for r in res])[P == p].mean()), 6) for p in range(o.N)] for kind in res[0][1]}
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
json.dump(dict(dataset='cremad', features=os.path.basename(path), seed=seed, people=o.N, n_test=len(P), draws=DRAWS, per_person=per), open(out, 'w'))
pop = np.array(S['per_person']['population'])
print(os.path.basename(path), seed, {kind: round(float(np.mean(np.array(v) - pop)), 2) for kind, v in per.items()}, flush=True)
