#!/usr/bin/env python3
"""Two more baselines and one control, on the folds, test images and example sets of run.py.

usage: python3 extra.py <kdef|cremad> <features.npz> <out.json> [seed]

    neutral   population classifier on features minus the neutral example of the example set
    lda       linear discriminant analysis whose class means are moved toward the person's
              examples, m_k = (1 - a) mu_k + a x_k; with one image per class the covariance
              comes from the training people; a and the shrinkage are tuned for each condition
    view      KDEF only: separate-take examples photographed from the angle of the test image
              (head and comp), to compare a change of take with a change of angle
"""
import json
import os
import sys

from run import LAM, crossfit, example_sets, feature_maps, folds_by_person, load, logits, mean_hits, rows, shift_hits
import numpy as np
from common import finite
from joblib import Parallel, delayed

MOVE = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
SHRINKAGE = (0.01, 0.03, 0.1, 0.3, 0.6)
NEUTRAL = {'kdef': 'NE', 'cremad': 'NEU'}


def lda_scores(o, i, q, groups, s):
    """scores of the moved discriminant for every (test image, example set), per value of a"""
    X, d = o.X, o.X.shape[1]
    mu = np.stack([X[i][o.E[i] == k].mean(0) for k in range(o.K)])
    V = X[i] - mu[o.E[i]]
    S = finite(V.T @ V) / (len(i) - o.K)
    w, U = np.linalg.eigh((1 - s) * S + s * np.trace(S) / d * np.eye(d))
    T = U / np.sqrt(w)                                       # whitening
    c = X[i].mean(0)
    A, Y, out = finite((mu - c) @ T), finite((X - c) @ T), {}
    for at, R in groups:
        y, ex = Y[q[at]], Y[R]                               # n x d, n x K x d
        ya, ye = y @ A.T, np.einsum('nd,nkd->nk', y, ex)
        aa, ae, ee = (A ** 2).sum(1), np.einsum('kd,nkd->nk', A, ex), (ex ** 2).sum(2)
        for a in MOVE:
            z = (1 - a) * ya + a * ye - 0.5 * ((1 - a) ** 2 * aa + 2 * a * (1 - a) * ae + a * a * ee)
            out.setdefault(a, []).append((at, z.argmax(1) == o.E[q[at]]))
    return {a: mean_hits(q, *map(np.concatenate, zip(*v))) for a, v in out.items()}


def view_sets(o, q):
    """one set per test image: the other series, photographed from the test image's own angle
    (the frontal photo where that file is blank)"""
    R = o.IDX[o.P[q], :, o.first[o.P[q], o.S[q]], o.V[q]]
    F = o.IDX[o.P[q], :, o.first[o.P[q], o.S[q]], o.mid]
    return [(np.arange(len(q)), np.where(R >= 0, R, F))]


def fold(o, te, rs, seed):
    X, tr = o.X, np.setdiff1d(np.arange(o.N), te)
    parts = np.array_split(np.random.default_rng(rs).permutation(tr), 5)          # as in run.py
    q, R, info = rows(o, te, o.ends), {}, {}
    y = o.E[q]
    # neutral reference
    ne = o.expr.index(NEUTRAL[o.ds])
    N = np.where(o.full[:, :, None], X[np.maximum(o.IDX[:, ne, :, o.mid], 0)], np.nan)
    for c in ('same', 'separate'):
        ref = o.S if c == 'same' else np.where(o.full[o.P, o.S], o.first[o.P, o.S], 0)
        info[f'strength_neutral_{c}'], _, f = crossfit(o, X - N[o.P, ref], tr, parts)
        (at, S), = example_sets(o, q, c)
        R[f'neutral|{c}'] = mean_hits(q, at, logits(f, X[q[at]] - X[S[:, ne]]).argmax(1) == y[at])
    # moved discriminant
    val = {}
    for h in parts:
        i, b = rows(o, np.setdiff1d(tr, h), o.all), rows(o, h, o.ends)
        for c in ('same', 'separate'):
            g = example_sets(o, b, c, first=True)
            for s in SHRINKAGE:
                for a, v in lda_scores(o, i, b, g, s).items():
                    val.setdefault((c, s, a), []).append(v.mean())
    for c in ('same', 'separate'):
        _, s, a = max([k for k in val if k[0] == c], key=lambda k: np.mean(val[k]))
        info[f'lda_{c}'] = [s, a]
        R[f'lda|{c}'] = lda_scores(o, rows(o, tr, o.all), q, example_sets(o, q, c), s)[a]
        if c == 'same':
            R['lda_population'] = lda_scores(o, rows(o, tr, o.all), q, example_sets(o, q, c), s)[0.0]
    # change of take without a change of angle
    if o.ds == 'kdef':
        _, zt, f = crossfit(o, X, tr, parts)
        val = {}
        for h in parts:
            a, b = rows(o, h, o.all), rows(o, h, o.ends)
            loc = np.full(len(X), -1)
            loc[a] = np.arange(len(a))
            G = feature_maps(o, rows(o, np.setdiff1d(tr, h), o.all), a)
            for m in ('head', 'comp'):
                for l, v in shift_hits(o, b, view_sets(o, b), G[m], loc, zt, LAM).items():
                    val.setdefault((m, l), []).append(v.mean())
        a = rows(o, te, o.all)
        loc = np.full(len(X), -1)
        loc[a] = np.arange(len(a))
        z = np.full((len(X), o.K), np.nan)
        z[a] = logits(f, X[a])
        R['population'] = (z[q].argmax(1) == y).astype(float)
        G = feature_maps(o, rows(o, tr, o.all), a)
        for m in ('head', 'comp'):
            l = max(LAM, key=lambda l: (np.mean(val[m, l]), l))
            info[f'lam_view_{m}'] = l
            R[f'{m}|view'] = shift_hits(o, q, view_sets(o, q), G[m], loc, z, (l,))[l]
    return dict(p=o.P[q], R=R, info=info)


def main(ds, path, out, seed=0, jobs=10):
    o = load(ds, path)
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, 1000 * seed + k, seed) for k, te in enumerate(folds_by_person(o.group, seed)))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    J = dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who),
             chosen=[r['info'] for r in res], per_person=per)
    json.dump(J, open(out, 'w'), indent=1)
    return J


if __name__ == '__main__':
    J = main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(os.environ.get('NJ', 10)))
    print(f"{J['dataset']} {J['features']} seed {J['seed']}: {J['people']} people, {J['n_test']} test images, written to {sys.argv[3]}")
