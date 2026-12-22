#!/usr/bin/env python3
"""CREMA-D: is it the take or the sentence that counts?

usage: python3 sentence_check.py <features.npz> <IEO features.npz> <run.py result> <center.py result> <out.json> [seed]

A separate take of run.py also has another sentence. One sentence (IEO) was spoken at three
intensities, so it offers takes with the same words. Test images: the frames at 20 and 80% of
the medium-intensity clips, five emotions. Example sets, one middle frame per emotion:
    same        the tested clips themselves
    low, high   another take of the same sentence, acted at low or at high intensity
    sentence    both of them, averaged
    other       other takes with other sentences (all complete ones, averaged)
The other takes with the same words also differ in intensity, so they do not isolate the take:
that is why `low` and `high` are kept apart. Neutral has one intensity, so its example is the
same clip in all sets but `other`. Models and settings are those of run.py and center.py;
nothing is tuned here. Added after the results of seed 0 had been seen; `low` and `high` were
separated after an independent check of the code.
"""
import json
import os
import sys

import center
from run import Logistic, feature_maps, folds_by_person, load, logits, rows, shift_hits
import numpy as np
from joblib import Parallel, delayed


def extend(o, path):
    """append the IEO clips as a series that no training set contains"""
    D = np.load(path)
    X = D['X'].astype(np.float64)
    n, s = len(o.X), o.full.shape[1]
    P, E, V = np.searchsorted(o.names, D['actor']), np.array([o.expr.index(e) for e in D['emotion']]), D['frame'].astype(int)
    assert (o.names[P] == D['actor']).all()
    o.X = np.vstack([o.X, X / np.linalg.norm(X, axis=1, keepdims=True)])
    o.P, o.E, o.V, o.S = np.r_[o.P, P], np.r_[o.E, E], np.r_[o.V, V], np.r_[o.S, np.full(len(X), s)]
    o.use = np.r_[o.use, np.ones(len(X), bool)]
    o.full = np.hstack([o.full, np.zeros((o.N, 1), bool)])
    o.IDX = np.concatenate([o.IDX, np.full((o.N, o.K, 1, 5), -1)], 2)
    L = np.array(['LO', 'MD', 'HI', 'XX'])
    o.IEO = np.full((o.N, o.K, 4, 5), -1)
    o.IEO[P, E, [int(np.where(L == l)[0][0]) for l in D['level']], V] = np.arange(n, n + len(X))
    return o


def fold(o, te, S, C):
    neu, five = o.expr.index('NEU'), [k for k, e in enumerate(o.expr) if e != 'NEU']
    q, sets = [], {c: ([], []) for c in ('same', 'low', 'high', 'sentence', 'other')}
    for p in te:
        I, neutral = o.IEO[p][five], o.IEO[p, neu, 3, o.mid]
        t = I[:, 1, list(o.ends)]
        if neutral < 0 or (I[:, :3, o.mid] < 0).any() or (t < 0).any():
            continue
        at = np.arange(len(q), len(q) + t.size)
        q += t.ravel().tolist()
        take = lambda l: np.r_[I[:, l, o.mid], neutral]
        for c, L in dict(same=[take(1)], low=[take(0)], high=[take(2)], sentence=[take(0), take(2)], other=[o.IDX[p, :, s, o.mid] for s in np.where(o.full[p])[0]]).items():
            assert (np.array(L) >= 0).all() and (np.sort(o.E[np.array(L)], 1) == np.arange(o.K)).all()
            sets[c][0].append(np.repeat(at, len(L))), sets[c][1].append(np.tile(np.array(L), (len(at), 1)))
    q, sets = np.array(q), {c: [(np.concatenate(a), np.concatenate(b))] for c, (a, b) in sets.items()}
    tr = np.setdiff1d(np.arange(o.N), te)
    i, a = rows(o, tr, o.all), np.where(np.isin(o.P, te))[0]
    assert not set(i) & set(a) and o.S[i].max() < o.full.shape[1] - 1
    z, loc = np.full((len(o.X), o.K), np.nan), np.full(len(o.X), -1)
    z[a], loc[a] = logits(Logistic(o.X[i], o.E[i])(S['strength']), o.X[a]), np.arange(len(a))
    G = feature_maps(o, i, a)['head']
    R = {'population': (z[q].argmax(1) == o.E[q]).astype(float)}
    for kind in ('same', 'separate'):
        B = center.fit(o, center.moved(o, kind, 1), i, S[f'strength_centre_{kind}'])
        for c in ('same',) if kind == 'same' else ('low', 'high', 'sentence', 'other'):
            l = S['lam'][f'head|{kind}']
            R[f'head|{c}'] = shift_hits(o, q, sets[c], G, loc, z, (l,))[l]
            for (m, l), v in center.hits(o, q, sets[c], B, {m: (C[f'{m}|{kind}'],) for m in center.METHODS}).items():
                R[f'{m}|{c}'] = v
    return dict(p=o.P[q], R=R)


def main(path, ieo, ref, ref2, out, seed=0, jobs=10):
    o, S, C = extend(load('cremad', path), ieo), json.load(open(ref)), json.load(open(ref2))
    assert (S['dataset'], S['seed'], S['features']) == ('cremad', seed, os.path.basename(path)) == (C['dataset'], C['seed'], C['features'])
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, S['chosen'][k], C['chosen'][k]) for k, te in enumerate(folds_by_person(o.group, seed)))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    json.dump(dict(dataset='cremad', features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who), per_person=per), open(out, 'w'), indent=1)
    p = np.mean(per['population'])
    print(os.path.basename(path), 'seed', seed, len(np.unique(who)), 'people', len(who), 'images, population %.1f' % p, {k: round(float(np.mean(v) - p), 1) for k, v in per.items() if k != 'population'})


if __name__ == '__main__':
    main(*sys.argv[1:6], int(sys.argv[6]) if len(sys.argv) > 6 else 0, int(os.environ.get('NJ', 10)))
