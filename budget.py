#!/usr/bin/env python3
"""CREMA-D: two and three takes per expression, one middle frame from each.

usage: python3 budget.py <features.npz> <results of run.py, same seed> <out.json> [seed]

run.py and center.py take the frames of two and three takes at 20, 50 and 80% of the clip, so
that takes can be compared with frames; with one, five and ten takes they use middle frames.
Here every example is a middle frame, so that the curve over the number of takes changes in
nothing else. Methods as in run.py (head, comp) and center.py (center, center_head,
center_comp). Added after the results of seed 0 had been seen.
"""
import json
import os
import sys

import center
import run
from run import COARSE, Logistic, example_sets, feature_maps, folds_by_person, load, logits, rows, shift_hits
import numpy as np
from joblib import Parallel, delayed

TAKES = tuple(int(k) for k in os.environ.get('TAKES', '2,3').split(','))


def fold(o, te, rs, seed, S, ks):
    run.FRAMES.clear()                                        # every example is a middle frame
    center.KINDS = {f'mid_{k}': ('takes', k) for k in ks}
    r = center.fold(o, te, rs, seed, S)
    tr = np.setdiff1d(np.arange(o.N), te)
    parts = np.array_split(np.random.default_rng(rs).permutation(tr), 5)

    def score(fit_on, people, first, lams):
        i, a, q = rows(o, fit_on, o.all), rows(o, people, o.all), rows(o, people, o.ends)
        z, loc = np.full((len(o.X), o.K), np.nan), np.full(len(o.X), -1)
        z[a], loc[a] = logits(Logistic(o.X[i], o.E[i])(S['strength']), o.X[a]), np.arange(len(a))
        G = feature_maps(o, i, a)
        return q, z, {(m, k): shift_hits(o, q, example_sets(o, q, 'takes', k, first), G[m], loc, z, lams(m, k)) for m in ('head', 'comp') for k in ks}
    val = [score(np.setdiff1d(tr, h), h, True, lambda m, k: COARSE)[2] for h in parts[:2]]
    best = {c: max(COARSE, key=lambda l: (np.mean([v[c][l].mean() for v in val]), l)) for c in val[0]}
    q, z, H = score(tr, te, False, lambda m, k: (best[m, k],))
    assert (o.P[q] == r['p']).all()
    r['R'].update({f'{m}|mid_{k}': h[best[m, k]] for (m, k), h in H.items()})
    r['R']['population'] = (z[q].argmax(1) == o.E[q]).astype(float)
    r['info'].update({f'{m}|mid_{k}': l for (m, k), l in best.items()})
    return r


def main(path, ref, out, seed=0, jobs=10, ks=TAKES):
    o, S = load('cremad', path), json.load(open(ref))
    assert (S['dataset'], S['seed'], S['features']) == ('cremad', seed, os.path.basename(path))
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, 1000 * seed + k, seed, S['chosen'][k], ks) for k, te in enumerate(folds_by_person(o.group, seed)))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    assert np.allclose(per['population'], S['per_person']['population'], atol=1e-3)
    json.dump(dict(dataset='cremad', features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who),
                   chosen=[r['info'] for r in res], per_person=per), open(out, 'w'), indent=1)
    print(os.path.basename(path), 'seed', seed, {k: round(float(np.mean(v) - np.mean(per['population'])), 1) for k, v in per.items() if k != 'population'})
    return per


if __name__ == '__main__':
    main(*sys.argv[1:4], int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(os.environ.get('NJ', 10)))
