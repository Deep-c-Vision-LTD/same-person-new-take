#!/usr/bin/env python3
"""The main result taken apart: by tested sentence (or KDEF series) and by expression, and
fine-tuning with a new take when its penalty was tuned for the same take.

usage: python3 parts_check.py <kdef|cremad> <features.npz> <results of run.py> <results of center.py> <out.json> [seed]

Nothing is tuned here: classifier strengths and lam are those that run.py and center.py chose,
so the means over all test images must equal their results. Added after all results had been seen.
"""
import json
import os
import sys

import center
from run import Logistic, example_sets, feature_maps, folds_by_person, load, logits, rows, shift_hits
import numpy as np
from joblib import Parallel, delayed


def fold(o, te, S, C):
    i, a, q = rows(o, np.setdiff1d(np.arange(o.N), te), o.all), rows(o, te, o.all), rows(o, te, o.ends)
    z, loc = np.full((len(o.X), o.K), np.nan), np.full(len(o.X), -1)
    z[a], loc[a] = logits(Logistic(o.X[i], o.E[i])(S['strength']), o.X[a]), np.arange(len(a))
    G, R = feature_maps(o, i, a)['head'], {'population': (z[q].argmax(1) == o.E[q]).astype(float)}
    for c in ('same', 'separate'):
        g = example_sets(o, q, c)
        for t in ('same', 'separate'):
            l = S['lam'][f'head|{t}']
            R[f'head|{c}' + ('' if t == c else f'_tuned_{t}')] = shift_hits(o, q, g, G, loc, z, (l,))[l]
        B = center.fit(o, center.moved(o, c, 1), i, S[f'strength_centre_{c}'])
        for (m, l), v in center.hits(o, q, g, B, {m: (C[f'{m}|{c}'],) for m in center.METHODS}).items():
            R[f'{m}|{c}'] = v
    return dict(q=q, R=R)


def main(ds, path, ref, cref, out, seed=0, jobs=10, only=None):
    o, S, C = load(ds, path), json.load(open(ref)), json.load(open(cref))
    assert S['features'] == C['features'] == os.path.basename(path) and S['seed'] == C['seed'] == seed
    F = list(enumerate(folds_by_person(o.group, seed)))[:only]
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, S['chosen'][k], C['chosen'][k]) for k, te in F)
    q = np.concatenate([r['q'] for r in res])
    table = lambda v, by, n: [[None if not w.any() else round(float(v[w].mean() * 100), 3) for w in ((o.P[q] == p) & (by[q] == k) for k in range(n))] for p in np.unique(o.P[q])]
    J = dict(dataset=ds, features=os.path.basename(path), seed=seed, n_test=len(q), series=o.full.shape[1], expressions=o.expr, by_series={}, by_expression={}, per_person={})
    for k in res[0]['R']:
        v = np.concatenate([r['R'][k] for r in res])
        J['per_person'][k] = [round(float(v[o.P[q] == p].mean() * 100), 5) for p in np.unique(o.P[q])]
        J['by_series'][k], J['by_expression'][k] = table(v, o.S, o.full.shape[1]), table(v, o.E, o.K)
    json.dump(J, open(out, 'w'), separators=(',', ':'))


if __name__ == '__main__':
    main(*sys.argv[1:6], int(sys.argv[6]) if len(sys.argv) > 6 else 0, int(os.environ.get('NJ', 10)),
         int(os.environ['ONLY']) if 'ONLY' in os.environ else None)
