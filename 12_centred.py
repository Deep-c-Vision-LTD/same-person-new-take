#!/usr/bin/env python3
"""Person-centring, alone and before fine-tuning, on both datasets.

usage: python3 12_centred.py <kdef|cremad> <features.npz> <out.json> [seed]

The mean of a person's examples estimates what all images of that person share (identity,
camera, light). Subtracting it needs the examples but not their labels.
    centre        population classifier trained and applied on centred features (label-free)
    centre_head   the same classifier after ordinary fine-tuning on the labelled examples
    centre_comp   the same classifier after fine-tuning with the compensated prior
Folds of people, example images and test images are those of 08_adapt.py. The centre of an
image is always the mean of the example set it is scored with, also for training people.
Metrics (S_b, S_w) are those of 08_adapt.py; C and lam are chosen on training people,
separately for every method and condition.
"""
import json
import os
import sys

from common import *                              # noqa: F401,F403
from adapt import LAM, scatter, solve
import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh

ds, path, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
D = np.load(path)
X = D['X'].astype(np.float64)
if ds == 'kdef':
    if 'fer_labels' in D.files:
        X = X[:, :-len(D['fer_labels'])]
    EX, ANG = ['AF', 'AN', 'DI', 'HA', 'NE', 'SA', 'SU'], ['FL', 'HL', 'S', 'HR', 'FR']
    ppl = np.unique(D['person'])
    P, E = np.searchsorted(ppl, D['person']), np.array([EX.index(e) for e in D['expr']])
    S, V = (D['series'] == 'B').astype(int), np.array([ANG.index(a) for a in D['angle']])
    use, MID, ENDS, ALL, ALT = ~D['blank'], 2, (1, 3), (2, 1, 3), 1
    group, BUDGET = np.array([p[0] for p in ppl]), {}
else:
    EX = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']
    ppl, sen = np.unique(D['actor']), np.unique(D['sentence'])
    P, E = np.searchsorted(ppl, D['actor']), np.array([EX.index(e) for e in D['emotion']])
    S, V = np.searchsorted(sen, D['sentence']), D['frame'].astype(int)
    use, MID, ENDS, ALL, ALT = np.ones(len(X), bool), 2, (0, 4), (0, 2, 4), 10
    group = np.zeros(len(ppl))
    BUDGET = {f'frames_{k}': ('f', k) for k in (1, 2, 3)}
    BUDGET.update({f'takes_{k}': ('t', k) for k in (1, 2, 3, 5, 10)})
X /= np.linalg.norm(X, axis=1, keepdims=True)
N, K, NS, d = len(ppl), len(EX), S.max() + 1, X.shape[1]
IDX = np.full((N, K, NS, 5), -1)
IDX[P[use], E[use], S[use], V[use]] = np.where(use)[0]
full = (IDX[:, :, :, MID] >= 0).all(1) if ds == 'kdef' else (IDX[:, :, :, list(ALL)] >= 0).all((1, 3))
FRAMES = {1: (2,), 2: (0, 4), 3: (0, 2, 4)}
COND, METHODS, y1 = ('same', 'separate'), ('centre', 'centre_head', 'centre_comp'), np.arange(K)


def rows(ps, v):
    return np.where(np.isin(P, ps) & np.isin(V, v) & use & full[P, S])[0]


def alternatives(q, n):
    R = np.empty((len(q), n), int)
    for i, r in enumerate(q):
        o = np.setdiff1d(np.where(full[P[r]])[0], S[r])
        R[i] = np.resize(np.roll(o, -(S[r] % len(o))), n)
    return R


def one(q, s, person=None):
    R = IDX[P[q] if person is None else person, :, s, MID]
    assert (R >= 0).all()
    return R


def many(q, alt, kind, k):
    if kind == 'f':
        R = np.concatenate([IDX[P[q], :, alt[:, 0], f] for f in FRAMES[k]], 1)
    else:
        R = np.concatenate([IDX[P[q], :, alt[:, j], MID] for j in range(k)], 1)
    assert (R >= 0).all()
    return R


def centred(q, R):
    return X[q] - X[R].mean(1)


def metric(i):
    """linear maps T of the two feature maps u(x) = [T (x - centre), 1], fitted on rows i"""
    sd = X[i].std(0) + 1e-6
    Sb, Sw = scatter(X, P, E, S, i, 'all')
    Sw = (1 - SHRINK) * Sw + SHRINK * np.trace(Sw) / d * np.eye(d)
    w, W = eigh(Sb, Sw, subset_by_index=[d - RANK, d - 1])
    F = X[i] - np.array([X[i][P[i] == p].mean(0) for p in range(N) if (P[i] == p).any()])[np.unique(P[i], return_inverse=True)[1]]
    T = finite(W * np.sqrt(np.maximum(w, 0)))
    return {'centre_head': np.diag(1 / sd / np.sqrt(d)), 'centre_comp': T / np.sqrt(((F @ T) ** 2).sum(1).mean())}


class Shift:
    """personal shift of the centred classifier f for queries q with example rows R (n x m)"""

    def __init__(self, f, T, q, R, y):
        key, inv = np.unique(R, axis=0, return_inverse=True)
        self.inv, m = inv.reshape(-1), R.shape[1]
        F = X[key] - X[key].mean(1, keepdims=True)                     # b,m,d
        self.ze = f(F.reshape(-1, d)).reshape(len(key), m, K)
        B = F @ T
        self.G, self.Y = B @ B.transpose(0, 2, 1) + 1, np.eye(K)[y]
        Q = centred(q, R)
        self.z, A, self.k = f(Q), Q @ T, np.empty(R.shape)
        for a in range(0, len(q), 512):
            s = slice(a, a + 512)
            self.k[s] = np.einsum('nmd,nd->nm', B[self.inv[s]], A[s]) + 1

    def __call__(self, lam):
        g = solve(self.G, self.ze, self.Y, lam)
        return self.z + np.einsum('nm,nmc->nc', self.k, g[self.inv])


def refs(q, c):
    return one(q, S[q] if c == 'same' else alternatives(q, 1)[:, 0])


def fold(te, rs):
    tr = np.setdiff1d(np.arange(N), te)
    rng = np.random.default_rng(rs)
    parts = np.array_split(rng.permutation(tr), 5)
    fit = lambda i, c, C: fit_lr(centred(i, refs(i, c)), E[i], C, K)
    C0, val = {}, {}
    for c in COND:                                # C on the first inner fold (all five on KDEF)
        acc = {C: [] for C in CS}
        for h in parts[:5 if ds == 'kdef' else 1]:
            a, b = rows(np.setdiff1d(tr, h), ALL), rows(h, ENDS)
            for C in CS:
                acc[C].append((fit(a, c, C)(centred(b, refs(b, c))).argmax(1) == E[b]).mean())
        C0[c] = max(CS, key=lambda C: (np.mean(acc[C]), -C))
    for n, h in enumerate(parts):
        i, q = rows(np.setdiff1d(tr, h), ALL), rows(h, ENDS)
        alt, T = alternatives(q, ALT), metric(i)
        for c in COND:
            f = fit(i, c, C0[c])
            for m in METHODS[1:]:
                a = Shift(f, T[m], q, refs(q, c), y1)
                for l in LAM:
                    val.setdefault((m, c, l), []).append((a(l).argmax(1) == E[q]).mean())
        if n < 2:                                 # f is now the classifier of the separate condition
            for b, (kind, k) in BUDGET.items():
                a = Shift(f, T['centre_comp'], q, many(q, alt, kind, k), np.tile(y1, k))
                for l in LAM[::2] if k > 3 else LAM:
                    val.setdefault(('centre_comp', b, l), []).append((a(l).argmax(1) == E[q]).mean())
    pick = lambda m, c: max([l for (a, b, l) in val if (a, b) == (m, c)], key=lambda l: (np.mean(val[m, c, l]), l))
    i, q = rows(tr, ALL), rows(te, ENDS)
    y, alt, T = E[q], alternatives(q, ALT), metric(i)
    if ds == 'kdef':
        other = np.array([rng.choice([p for p in te if p != j]) for j in P[q]])
    else:
        other = np.array([rng.choice([p for p in te if p != P[r] and full[p, alt[n]].all()] or [p for p in tr if full[p].all()]) for n, r in enumerate(q)])
    R, best = {}, {}
    hit = lambda L: (L.argmax(1) == y).astype(float)
    for c in COND:
        f = fit(i, c, C0[c])
        sets = [one(q, S[q])] if c == 'same' else [one(q, alt[:, j]) for j in range(ALT)]
        R[f'centre|{c}'] = np.mean([hit(f(centred(q, r))) for r in sets], 0)
        for m in METHODS[1:]:
            best[f'{m}|{c}'] = l = pick(m, c)
            R[f'{m}|{c}'] = np.mean([hit(Shift(f, T[m], q, r, y1)(l)) for r in sets], 0)
    sets = [one(q, alt[:, j], other) for j in range(ALT)]
    R['centre|other_person'] = np.mean([hit(f(centred(q, r))) for r in sets], 0)
    for m in METHODS[1:]:
        R[f'{m}|other_person'] = np.mean([hit(Shift(f, T[m], q, r, y1)(best[f'{m}|separate'])) for r in sets], 0)
    for b, (kind, k) in BUDGET.items():
        best[f'centre_comp|{b}'] = l = pick('centre_comp', b)
        rs_ = [many(q, np.roll(alt, -j, 1), kind, k) for j in range(ALT if k < 10 else 1)]
        R[f'centre|{b}'] = np.mean([hit(f(centred(q, r))) for r in rs_], 0)
        R[f'centre_comp|{b}'] = np.mean([hit(Shift(f, T['centre_comp'], q, r, np.tile(y1, k))(l)) for r in rs_], 0)
    return dict(p=P[q], R=R, lam=best, C=C0)


res = Parallel(n_jobs=int(os.environ.get('NJ', 5)))(delayed(fold)(f, 1000 * seed + k) for k, f in enumerate(folds_by_person(group, seed)))
who = np.concatenate([r['p'] for r in res])
M = {k: np.array([np.concatenate([r['R'][k] for r in res])[who == p].mean() for p in np.unique(who)]) * 100 for k in res[0]['R']}
B = Boot(len(np.unique(who)))
J = dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who), C=[r['C'] for r in res],
         accuracy={k: B.ci(v) for k, v in M.items()}, lam=[r['lam'] for r in res], per_person={k: [round(float(x), 3) for x in v] for k, v in M.items()})
json.dump(J, open(out, 'w'), indent=1)
print(f"== {ds} {J['features']} seed {seed}: {J['people']} people, {J['n_test']} test images; accuracy same / separate / other person")
for m in METHODS:
    print(f"  {m:12s}", ' / '.join('%.1f' % M[f'{m}|{c}'].mean() for c in ('same', 'separate', 'other_person')), '| lam', [r['lam'].get(m + '|separate') for r in res][:5], '| C', [r['C']['separate'] for r in res][:5])
if BUDGET:
    for m in ('centre', 'centre_comp'):
        print(f'  budget {m}:', {b: round(M[f'{m}|{b}'].mean(), 1) for b in BUDGET})
