#!/usr/bin/env python3
"""Centering followed by adaptation, on the folds, test images and example sets of run.py.

usage: python3 center.py <kdef|cremad> <features.npz> <results of run.py, same seed> <out.json> [seed]

For an example set with mean m, the test image and the examples are moved by -m. The
population classifier is trained on images moved in the same way (each by the mean of an
example set of its own person and of the same kind).

    center        this classifier alone; the labels of the examples are not used
    center_head   fine-tuning on top of it: equation (1) on centered features
    center_comp   the same with the compensated prior, from centered features

The regularisation of the classifier is the one that run.py chose for centering, fold by
fold. lam is tuned on training people for each method and condition.
"""
import json
import os
import sys

from run import COARSE, LAM, Logistic, example_sets, folds_by_person, load, logits, many_labels, rows, solve_each, wrong_people
import numpy as np
from adapt import scatter
from common import RANK, SHRINK, finite
from joblib import Parallel, delayed
from scipy.linalg import eigh

METHODS = ('center_head', 'center_comp')
KINDS = {'same': ('same', 1), 'separate': ('separate', 1), **{f'{t}_{k}': (t, k) for t, k in
         (('frames', 2), ('frames', 3), ('takes', 2), ('takes', 3), ('takes', 5), ('takes', 10))}}


def moved(o, kind, k):
    """every image minus the mean of the first example set of its series"""
    p, s = np.where(o.full)
    r, M = o.IDX[p, 0, s, o.mid], np.full((o.N, o.full.shape[1], o.X.shape[1]), np.nan)
    for at, R in example_sets(o, r, kind, k, first=True):
        M[p[at], s[at]] = o.X[R].mean(1)
    return o.X - M[o.P, o.S]


def fit(o, F, i, strength, init=None):
    """classifier and feature maps from rows i of the moved features F"""
    m = Logistic(F[i], o.E[i])
    if init is not None:
        m.m.coef_, m.m.intercept_, m.m.classes_ = (np.array(v) for v in init)
    f = m(strength)
    d = F.shape[1]
    Sb, Sw = scatter(F, o.P, o.E, o.S, i, 'all')
    w, V = eigh(Sb, (1 - SHRINK) * Sw + SHRINK * np.trace(Sw) / d * np.eye(d), subset_by_index=[d - RANK, d - 1])
    T = V * np.sqrt(np.maximum(w, 0))
    T = T / np.sqrt((((F[i] - m.mu) @ T) ** 2).sum(1).mean())
    return dict(f=f, mu=m.mu, sd=m.sd * np.sqrt(d), T=T, init=(m.m.coef_, m.m.intercept_, m.m.classes_))


def hits(o, q, groups, B, lams):
    """share of its example sets with which every test image is classified correctly;
    lams: {method: values}. Returns {('center', None): ..., (method, lam): ...}"""
    H, n = {('center', None): np.zeros(len(q))}, np.zeros(len(q))
    maps = {'center_head': lambda A: (A - B['mu']) / B['sd'], 'center_comp': lambda A: finite((A - B['mu']) @ B['T'])}
    for at, R in groups:
        key, inv = np.unique(R, axis=0, return_inverse=True)
        inv, m = inv.reshape(-1), o.X[key].mean(1)
        ex = o.X[key] - m[:, None]                                            # sets x examples x d
        ze, Y, y = np.stack([logits(B['f'], e) for e in ex]), np.eye(o.K)[o.E[key]], o.E[q[at]]
        n += np.bincount(at, minlength=len(q))
        U = {a: maps[a](ex) for a in lams}
        g = {(a, l): solve_each(u @ u.transpose(0, 2, 1) + 1, ze, Y, l) for a, u in U.items() for l in lams[a]}
        for c in range(0, len(at), 1024):
            c = slice(c, c + 1024)
            x = o.X[q[at[c]]] - m[inv[c]]
            z = logits(B['f'], x)
            H['center', None] += np.bincount(at[c], weights=z.argmax(1) == y[c], minlength=len(q))
            for a, u in U.items():
                k = np.einsum('nd,nmd->nm', maps[a](x), u[inv[c]]) + 1         # + 1: the constant
                for l in lams[a]:
                    ok = (z + np.einsum('nm,nmc->nc', k, g[a, l][inv[c]])).argmax(1) == y[c]
                    key_ = (a, l)
                    H.setdefault(key_, np.zeros(len(q)))
                    H[key_] += np.bincount(at[c], weights=ok, minlength=len(q))
    assert (n > 0).all()
    return {k: h / n for k, h in H.items()}


def fold(o, te, rs, seed, strength):
    rng, tr = np.random.default_rng(rs), np.setdiff1d(np.arange(o.N), te)
    parts = np.array_split(rng.permutation(tr), 5)                            # as in run.py
    wrong, q, R, lam, start = wrong_people(o, te, rng), rows(o, te, o.ends), {}, {}, {}
    inner = [rows(o, np.setdiff1d(tr, h), o.all) for h in parts]
    for c, (kind, k) in KINDS.items():
        if not o.budgets and c not in ('same', 'separate'):
            continue
        main = c in ('same', 'separate')
        F, s = moved(o, kind, k), strength['strength_centre_' + ('same' if c == 'same' else 'separate')]
        jobs = [(c, lambda b, first, w: example_sets(o, b, kind, k, first=first))]
        if c == 'separate':
            jobs.append(('other', lambda b, first, w: example_sets(o, b, 'other', first=first, wrong=w)))
        if c == 'takes_10':
            jobs += [(m, lambda b, first, w, held=held: many_labels(o, b, held, seed)) for m, held in (('many_frames', False), ('many_clips', True))]
        val, grid = {}, LAM if main else COARSE
        for n in range(5 if main else 2):
            B = fit(o, F, inner[n], s, start.get(n))
            start.setdefault(n, B['init'])
            b, w = rows(o, parts[n], o.ends), wrong_people(o, parts[n], np.random.default_rng([rs, n]))
            for name, sets in jobs:
                for key, v in hits(o, b, sets(b, True, w), B, {a: grid for a in METHODS}).items():
                    val.setdefault((name, *key), []).append(v.mean())
        B = fit(o, F, rows(o, tr, o.all), s, start.get('all'))
        start.setdefault('all', B['init'])
        for name, sets in jobs:
            best = {a: max(grid, key=lambda l: (np.mean(val[name, a, l]), l)) for a in METHODS}
            lam.update({f'{a}|{name}': l for a, l in best.items()})
            for (a, l), v in hits(o, q, sets(q, False, wrong), B, {a: (l,) for a, l in best.items()}).items():
                R[f'{a}|{name}'] = v
    return dict(p=o.P[q], R=R, info=lam)


def main(ds, path, ref, out, seed=0, jobs=10, only=None):
    o, S = load(ds, path), json.load(open(ref))
    assert (S['dataset'], S['seed'], S['features']) == (ds, seed, os.path.basename(path))
    F = list(enumerate(folds_by_person(o.group, seed)))
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, 1000 * seed + k, seed, S['chosen'][k]) for k, te in (F if only is None else F[:only]))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    J = dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who),
             chosen=[r['info'] for r in res], per_person=per)
    json.dump(J, open(out, 'w'), indent=1)
    return J


if __name__ == '__main__':
    J = main(*sys.argv[1:5], int(sys.argv[5]) if len(sys.argv) > 5 else 0, int(os.environ.get('NJ', 10)))
    print(f"{J['dataset']} {J['features']} seed {J['seed']}: {J['people']} people, {J['n_test']} test images, written to {sys.argv[4]}")
