#!/usr/bin/env python3
"""Fine-tuning on a person's own examples, plain and nuisance-compensated, on both datasets.

usage: python3 08_adapt.py <kdef|cremad> <features.npz> <out.json> [seed]

Same people folds, population classifier, example photos and test photos as 02_kdef.py and
05_cremad.py. lam is chosen on training people, separately for every method and condition.
"""
import json
import os
import sys

from common import *                              # noqa: F401,F403
from adapt import LAM, Personal, spaces
import numpy as np
from joblib import Parallel, delayed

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
    group, METHODS, BUDGET = np.array([p[0] for p in ppl]), ('head', 'comp', 'comp_within', 'comp_none'), {}
else:
    EX = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']
    ppl, sen = np.unique(D['actor']), np.unique(D['sentence'])
    P, E = np.searchsorted(ppl, D['actor']), np.array([EX.index(e) for e in D['emotion']])
    S, V = np.searchsorted(sen, D['sentence']), D['frame'].astype(int)
    use, MID, ENDS, ALL, ALT = np.ones(len(X), bool), 2, (0, 4), (0, 2, 4), 10
    group, METHODS = np.zeros(len(ppl)), ('head', 'comp', 'comp_within', 'comp_none')
    BUDGET = {f'frames_{k}': ('f', k) for k in (1, 2, 3)}
    BUDGET.update({f'takes_{k}': ('t', k) for k in (1, 2, 3, 5, 10)})
X /= np.linalg.norm(X, axis=1, keepdims=True)
N, K, NS = len(ppl), len(EX), S.max() + 1
IDX = np.full((N, K, NS, 5), -1)
IDX[P[use], E[use], S[use], V[use]] = np.where(use)[0]
full = (IDX[:, :, :, MID] >= 0).all(1) if ds == 'kdef' else (IDX[:, :, :, list(ALL)] >= 0).all((1, 3))
FRAMES = {1: (2,), 2: (0, 4), 3: (0, 2, 4)}
COND, y1 = ('same', 'separate'), np.arange(K)


def rows(ps, v):
    return np.where(np.isin(P, ps) & np.isin(V, v) & use & full[P, S])[0]


def alternatives(q, n):
    """n other complete takes of the same person for every query (cyclic, no chance)."""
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
    """examples for a budget of k labelled frames per expression; labels are y1 repeated k times"""
    if kind == 'f':
        R = np.concatenate([IDX[P[q], :, alt[:, 0], f] for f in FRAMES[k]], 1)
    else:
        R = np.concatenate([IDX[P[q], :, alt[:, j], MID] for j in range(k)], 1)
    assert (R >= 0).all()
    return R


def population(tr, parts):
    """out-of-fold logits for training people and logits of the final classifier, all rows"""
    q = rows(tr, ENDS)
    if ds == 'kdef':
        oof = {C: np.zeros((len(X), K)) for C in CS}
        for h in parts:
            a, b = rows(np.setdiff1d(tr, h), ALL), rows(h, ALL)
            for C in CS:
                oof[C][b] = fit_lr(X[a], E[a], C, K)(X[b])
        C0 = max(CS, key=lambda C: ((oof[C][q].argmax(1) == E[q]).mean(), -C))
        zt = oof[C0]
    else:
        a, b = rows(np.setdiff1d(tr, parts[0]), ALL), rows(parts[0], ENDS)
        C0 = max(CS, key=lambda C: ((fit_lr(X[a], E[a], C, K)(X[b]).argmax(1) == E[b]).mean(), -C))
        zt = np.zeros((len(X), K))
        for h in parts:
            a, b = rows(np.setdiff1d(tr, h), ALL), rows(h, ALL)
            zt[b] = fit_lr(X[a], E[a], C0, K)(X[b])
    i = rows(tr, ALL)
    return C0, zt, fit_lr(X[i], E[i], C0, K)(X)


def fold(te, rs):
    tr = np.setdiff1d(np.arange(N), te)
    rng = np.random.default_rng(rs)
    parts = np.array_split(rng.permutation(tr), 5)
    C0, zt, z = population(tr, parts)
    val = {}
    for n, h in enumerate(parts):
        U = spaces(X, P, E, S, rows(np.setdiff1d(tr, h), ALL), METHODS)
        q = rows(h, ENDS)
        alt = alternatives(q, ALT)
        for m in METHODS:
            for c in COND:
                f = Personal(U[m], zt, q, one(q, S[q] if c == 'same' else alt[:, 0]), y1, K)
                for l in LAM:
                    val.setdefault((m, c, l), []).append((f(l).argmax(1) == E[q]).mean())
            if m in ('head', 'comp') and n < 2:
                for b, (kind, k) in BUDGET.items():
                    f = Personal(U[m], zt, q, many(q, alt, kind, k), np.tile(y1, k), K)
                    for l in LAM[::2] if k > 3 else LAM:
                        val.setdefault((m, b, l), []).append((f(l).argmax(1) == E[q]).mean())
    pick = lambda m, c: max([l for (a, b, l) in val if (a, b) == (m, c)], key=lambda l: (np.mean(val[m, c, l]), l))
    U, q = spaces(X, P, E, S, rows(tr, ALL), METHODS), rows(te, ENDS)
    y, alt = E[q], alternatives(q, ALT)
    if ds == 'kdef':
        other = np.array([rng.choice([p for p in te if p != j]) for j in P[q]])
    else:
        other = np.array([rng.choice([p for p in te if p != P[r] and full[p, alt[n]].all()] or [p for p in tr if full[p].all()]) for n, r in enumerate(q)])
    R, best = {'population': (z[q].argmax(1) == y).astype(float)}, {}
    for m in METHODS:
        for c in COND:
            best[f'{m}|{c}'] = l = pick(m, c)
            if c == 'same':
                R[f'{m}|same'] = (Personal(U[m], z, q, one(q, S[q]), y1, K)(l).argmax(1) == y).astype(float)
            else:
                R[f'{m}|separate'] = np.mean([Personal(U[m], z, q, one(q, alt[:, j]), y1, K)(l).argmax(1) == y for j in range(ALT)], 0)
                R[f'{m}|other_person'] = np.mean([Personal(U[m], z, q, one(q, alt[:, j], other), y1, K)(l).argmax(1) == y for j in range(ALT)], 0)
    for b, (kind, k) in BUDGET.items():
        for m in ('head', 'comp'):
            best[f'{m}|{b}'] = l = pick(m, b)
            shifts = range(ALT if k < 10 else 1)   # every other take is used first once
            R[f'{m}|{b}'] = np.mean([Personal(U[m], z, q, many(q, np.roll(alt, -j, 1), kind, k), np.tile(y1, k), K)(l).argmax(1) == y for j in shifts], 0)
    return dict(p=P[q], y=y, R=R, lam=best, C=C0)


res = Parallel(n_jobs=int(os.environ.get('NJ', 5)))(delayed(fold)(f, 1000 * seed + k) for k, f in enumerate(folds_by_person(group, seed)))
who = np.concatenate([r['p'] for r in res])
used = np.unique(who)
B = Boot(len(used))
M = {k: np.array([np.concatenate([r['R'][k] for r in res])[who == p].mean() for p in used]) * 100 for k in res[0]['R']}
g = {k: v - M['population'] for k, v in M.items()}
J = dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(used), n_test=len(who), C=[r['C'] for r in res],
         accuracy={k: B.ci(v) for k, v in M.items()}, gain={k: B.ci(v) for k, v in g.items() if k != 'population'},
         share={m: B.ratio(g[f'{m}|separate'], g[f'{m}|same']) for m in METHODS},
         same_minus_separate={m: B.ci(M[f'{m}|same'] - M[f'{m}|separate']) for m in METHODS},
         comp_minus={m: B.ci(M['comp|separate'] - M[f'{m}|separate']) for m in METHODS if m != 'comp'},
         takes_minus_frames={f'{m}_{k}': B.ci(M[f'{m}|takes_{k}'] - M[f'{m}|frames_{k}']) for m in ('head', 'comp') for k in (2, 3)} if BUDGET else {},
         lam=[r['lam'] for r in res], per_person={k: [round(float(x), 3) for x in v] for k, v in M.items()})
json.dump(J, open(out, 'w'), indent=1)
f = lambda v: f'{v[0]:+5.1f} [{v[1]:+.1f},{v[2]:+.1f}]'
print(f"== {ds} {J['features']} seed {seed}: {J['people']} people, {J['n_test']} test photos, population {J['accuracy']['population'][0]:.1f}")
for m in METHODS:
    print(f"  {m:12s} same {f(J['gain'][m + '|same'])}  separate {f(J['gain'][m + '|separate'])}  share {J['share'][m][0]:3.0f}%  other person {f(J['gain'][m + '|other_person'])}  | comp minus this, separate: {f(J['comp_minus'][m]) if m in J['comp_minus'] else '-'} | lam {[r['lam'][m + '|separate'] for r in res][:5]}")
if BUDGET:
    for m in ('head', 'comp'):
        print(f'  budget {m}:', {b: J['gain'][f'{m}|{b}'][0] for b in BUDGET}, '| takes minus frames', {k: f(v) for k, v in J['takes_minus_frames'].items() if k.startswith(m)})
