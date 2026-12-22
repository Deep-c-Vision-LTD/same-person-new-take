#!/usr/bin/env python3
"""How much of a person repeats in another take?

usage: python3 repeat.py <kdef|cremad> <features.npz> <results of run.py, same seed> <out.json> [seed]

Population logits of every image come from the classifier that has not seen its person. For
person p, series s and expression e, with a_ps the mean over the K expressions,

    z_pse = a_ps + (z_pse - a_ps),      r_pse = (z_pse - a_ps) - mean over people

(means over the people of the same fold, who share a classifier; logits are scaled to unit
mean square in each fold)

a_ps is what centering removes, r_pse is the person's own way of showing expression e. The
example view (frontal photo, middle frame) of one take is compared with the test views (half
profiles, frames at 20 and 80%) of the same take and of the person's other takes. From every
product of two images of one person the mean product of the same two series between that person
and the others of the fold is subtracted, which leaves the covariance over people without the
bias that a mean over few people brings. Reported are correlations: covariance over the root of
the two variances, 1 if the part is the same in both images and 0 if it is unrelated, and the
share of the covariance that is carried over to another take. Per-person sums are stored for
the bootstrap.
"""
import json
import os
import sys

from run import Logistic, folds_by_person, load, logits, rows
import numpy as np
from joblib import Parallel, delayed


def oof(o, te, strength):
    i, a = rows(o, np.setdiff1d(np.arange(o.N), te), o.all), rows(o, te, o.all)
    return a, logits(Logistic(o.X[i], o.E[i])(strength), o.X[a])


def personal(G, P, C, same):
    """for each person the mean product of two of the person's images (rows and columns of G,
    from the same series or from two different ones) minus the mean product with other people"""
    pair = (C[:, None] == C) == same
    own = P[:, None] == P
    r = {}
    for p in np.unique(P):
        me = P == p
        cross = pair & (me[:, None] ^ me)
        r[p] = G[pair & own & me[:, None]].mean() - G[cross].mean()
    return r


def main(ds, path, ref, out, seed=0, jobs=4):
    o, S = load(ds, path), json.load(open(ref))
    assert (S['dataset'], S['seed'], S['features']) == (ds, seed, os.path.basename(path))
    Z = np.full((len(o.X), o.K), np.nan)
    F, folds = np.zeros(o.N, int), folds_by_person(o.group, seed)
    for k, (a, z) in enumerate(Parallel(n_jobs=jobs)(delayed(oof)(o, te, S['chosen'][k]['strength']) for k, te in enumerate(folds))):
        z = z - z.mean(1, keepdims=True)
        Z[a], F[folds[k]] = z / np.sqrt((z ** 2).mean()), k
    P, C = np.where(o.full)                                        # complete series
    V = {}
    for v in (o.mid, *o.ends):
        r = o.IDX[P, :, C, v]                                      # series x expressions
        z = np.where((r >= 0)[:, :, None], Z[np.maximum(r, 0)], np.nan)
        a = np.nanmean(z, 1)
        d = z - a[:, None]
        for k in range(len(folds)):
            i = F[P] == k
            d[i], a[i] = d[i] - np.nanmean(d[i], 0), a[i] - a[i].mean(0)
        V[v] = (np.nan_to_num(d), a)                               # blank photos count as zero
    T = {f'{part}_{c}': np.zeros(o.N) for part in ('own', 'mean') for c in ('same', 'sep', 'ex', 'te')}
    for te in folds:
        i = np.where(np.isin(P, te))[0]
        for v in o.ends:
            for part, k in (('own', 0), ('mean', 1)):
                x, t = (V[w][k][i].reshape(len(i), -1) for w in (o.mid, v))
                for name, a, b, same in (('same', x, t, True), ('sep', x, t, False), ('ex', x, x, True), ('te', t, t, True)):
                    for p, c in personal(a @ b.T, P[i], C[i], same).items():
                        T[f'{part}_{name}'][p] += c
    b = np.random.default_rng(12345).integers(0, o.N, (10000, o.N))
    R = {}
    for part in ('own', 'mean'):
        for c in ('same', 'sep'):
            f = lambda w: (T[f'{part}_{c}'][w].sum(-1) / np.sqrt(T[f'{part}_ex'][w].sum(-1) * T[f'{part}_te'][w].sum(-1)))
            v = f(b)
            R[f'{part}_{c}'] = [float(f(np.arange(o.N))), *map(float, np.percentile(v, [2.5, 97.5]))]
        v = T[f'{part}_sep'][b].sum(1) / T[f'{part}_same'][b].sum(1)
        R[f'{part}_carried'] = [float(T[f'{part}_sep'].sum() / T[f'{part}_same'].sum()), *map(float, np.percentile(v, [2.5, 97.5]))]
    json.dump(dict(dataset=ds, features=os.path.basename(path), seed=seed, result=R, per_person={k: list(map(float, v)) for k, v in T.items()}), open(out, 'w'), indent=1)
    return R


if __name__ == '__main__':
    R = main(*sys.argv[1:5], int(sys.argv[5]) if len(sys.argv) > 5 else 0, int(os.environ.get('NJ', 4)))
    print(sys.argv[1], os.path.basename(sys.argv[2]), {k: '%.2f [%.2f, %.2f]' % tuple(v) for k, v in R.items()})
