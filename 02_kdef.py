#!/usr/bin/env python3
"""KDEF: is one example per expression still useful when it comes from another take?

usage: python3 02_kdef.py <features.npz> <out.json> [seed]

Each person posed seven expressions (series A) and later all of them again (series B).
Example = the person's FRONTAL photo of each expression, all seven from one series.
Test    = the two HALF-PROFILE photos. Every test photo is scored twice:
    same      examples from its own series: the true one is the same held pose
    separate  examples from the other series: another performance
Test photos, angle change and number of examples are identical in the two conditions, and
because all seven examples share one series, whatever a whole series shares (hair, light)
cannot help to choose among them.
"""
import json
import os
import sys

from common import *                              # noqa: F401,F403  (sets thread limits first)
import numpy as np
from joblib import Parallel, delayed

path, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
D = np.load(path)
EXPR, ANG = ['AF', 'AN', 'DI', 'HA', 'NE', 'SA', 'SU'], ['FL', 'HL', 'S', 'HR', 'FR']
people = np.unique(D['person'])
P = np.searchsorted(people, D['person'])
E = np.array([EXPR.index(e) for e in D['expr']])
S = (D['series'] == 'B').astype(int)
A = np.array([ANG.index(a) for a in D['angle']])
ok = ~D['blank']
X = D['X'].astype(np.float64)
if 'fer_labels' in D.files:
    X = X[:, :-len(D['fer_labels'])]
X /= np.linalg.norm(X, axis=1, keepdims=True)
FRONT, HALF, K = 2, (1, 3), 7
IDX = np.full((70, K, 2, 5), -1)
IDX[P[ok], E[ok], S[ok], A[ok]] = np.where(ok)[0]
assert (IDX[:, :, :, FRONT] >= 0).all()
COND = ('same', 'separate')
# name -> (projection, centring)
REPS = {'raw': ('none', 'global'), 'raw_person': ('none', 'person'),
        'lda': ('lda', 'global'), 'wccn': ('wccn', 'person'),
        'take': ('take', 'global'), 'take_person': ('take', 'person')}


def rows(ps, angles):
    return np.where(np.isin(P, ps) & np.isin(A, angles) & ok)[0]


def refs(q, cond, person=None):
    s = S[q] if cond == 'same' else 1 - S[q]
    return IDX[P[q] if person is None else person, :, s, FRONT]


def projections(ps):
    i = rows(ps, (FRONT, *HALF))
    return {'none': None, 'lda': discriminant(X, P, E, i, within_person=False),
            'wccn': discriminant(X, P, E, i, between=False), 'take': discriminant(X, P, E, i)}


def fold(te, rs):
    tr = np.setdiff1d(np.arange(70), te)
    rng = np.random.default_rng(rs)
    near = (FRONT, *HALF)
    q_tr, q_te, f_te = rows(tr, HALF), rows(te, HALF), rows(te, (FRONT,))
    y_tr, y_te, y_f = E[q_tr], E[q_te], E[f_te]
    oof = {C: np.zeros((len(X), K)) for C in CS}
    coof = {(r, c): np.zeros((len(X), K)) for r in REPS for c in COND}
    poof = np.zeros((len(X), K))
    for h in np.array_split(rng.permutation(tr), 5):
        g = np.setdiff1d(tr, h)
        a, b, bh = rows(g, near), rows(h, near), rows(h, HALF)
        for C in CS:
            oof[C][b] = fit_lr(X[a], E[a], C, K)(X[b])
        W, mu = projections(g), X[a].mean(0)
        for r, (w, ctr) in REPS.items():
            for c in COND:
                coof[r, c][bh] = match(X, bh, refs(bh, c), W[w], mu, ctr)
        fr = rows(g, (FRONT,))
        proto = np.array([X[fr[E[fr] == e]].mean(0) for e in range(K)])
        XX = np.vstack([X, proto])
        poof[bh] = match(XX, bh, np.tile(np.arange(len(X), len(X) + K), (len(bh), 1)), W['take'], mu)
    C0 = max(CS, key=lambda C: ((oof[C][q_tr].argmax(1) == y_tr).mean(), -C))
    i = rows(tr, near)
    pop = fit_lr(X[i], E[i], C0, K)
    z_tr, z, zf = oof[C0][q_tr], pop(X[q_te]), pop(X[f_te])
    W, mu = projections(tr), X[i].mean(0)
    other = np.array([rng.choice([p for p in te if p != j]) for j in P[q_te]])
    R, F, V = {'population': z.argmax(1) == y_te}, {'population': zf.argmax(1) == y_f}, {}
    V['population'] = (z_tr.argmax(1) == y_tr).mean()
    # population evidence in the SAME projection, still without any example of the person
    fr = rows(tr, (FRONT,))
    XX = np.vstack([X, [X[fr[E[fr] == e]].mean(0) for e in range(K)]])
    pr = np.arange(len(X), len(X) + K)
    a, b = fuse(z_tr, poof[q_tr], y_tr)
    R['population_plus'] = (a * z + b * match(XX, q_te, np.tile(pr, (len(q_te), 1)), W['take'], mu)).argmax(1) == y_te
    F['population_plus'] = (a * zf + b * match(XX, f_te, np.tile(pr, (len(f_te), 1)), W['take'], mu)).argmax(1) == y_f
    V['population_plus'] = ((a * z_tr + b * poof[q_tr]).argmax(1) == y_tr).mean()
    for r, (w, ctr) in REPS.items():
        t = {c: fuse(z_tr, coof[r, c][q_tr], y_tr) for c in COND}
        for c in COND:
            s = match(X, q_te, refs(q_te, c), W[w], mu, ctr)
            R[f'own_{r}|{c}'] = s.argmax(1) == y_te
            R[f'fused_{r}|{c}'] = (t[c][0] * z + t[c][1] * s).argmax(1) == y_te
            V[f'fused_{r}|{c}'] = ((t[c][0] * z_tr + t[c][1] * coof[r, c][q_tr]).argmax(1) == y_tr).mean()
        s = match(X, q_te, refs(q_te, 'separate'), W[w], mu, ctr)
        R[f'fused_{r}|tuned_on_same'] = (t['same'][0] * z + t['same'][1] * s).argmax(1) == y_te
        s = match(X, q_te, refs(q_te, 'separate', other), W[w], mu, ctr)
        R[f'fused_{r}|other_person'] = (t['separate'][0] * z + t['separate'][1] * s).argmax(1) == y_te
        s = match(X, f_te, refs(f_te, 'separate'), W[w], mu, ctr)
        F[f'fused_{r}|separate'] = (t['separate'][0] * zf + t['separate'][1] * s).argmax(1) == y_f
    # with the expression held fixed, does the example reveal the take? (chance 50%)
    two = IDX[P[q_te], E[q_te]][:, :, FRONT]
    for r in ('raw', 'take'):
        R[f'take_revealed_{r}'] = match(X, q_te, two, W[REPS[r][0]], mu).argmax(1) == S[q_te]
    return dict(p=P[q_te], y=y_te, R=R, pf=P[f_te], F=F, V=V, C=C0)


res = Parallel(n_jobs=int(os.environ.get('NJ', 10)))(
    delayed(fold)(f, 1000 * seed + k) for k, f in enumerate(folds_by_person(np.array([p[0] for p in people]), seed)))
who, yy, wf = (np.concatenate([r[k] for r in res]) for k in ('p', 'y', 'pf'))
B = Boot(70)
per = lambda v, w: np.array([v[w == p].mean() for p in range(70)]) * 100
M = {k: per(np.concatenate([r['R'][k] for r in res]), who) for k in res[0]['R']}
MF = {k: per(np.concatenate([r['F'][k] for r in res]), wf) for k in res[0]['F']}
base = M['population']
J = dict(features=os.path.basename(path), seed=seed, n_test=int(len(who)), people=70, C=[r['C'] for r in res],
         accuracy={k: B.ci(v) for k, v in M.items()},
         gain={k: B.ci(v - base) for k, v in M.items() if k != 'population' and 'revealed' not in k},
         gain_over_plus={k: B.ci(v - M['population_plus']) for k, v in M.items() if k.startswith('fused_take')},
         survives={r: B.ratio(M[f'fused_{r}|separate'] - base, M[f'fused_{r}|same'] - base) for r in REPS},
         same_minus_separate={f'{t}_{r}': B.ci(M[f'{t}_{r}|same'] - M[f'{t}_{r}|separate']) for r in REPS for t in ('own', 'fused')},
         frontal={k: B.ci(v) for k, v in MF.items()},
         frontal_gain={k: B.ci(v - MF['population']) for k, v in MF.items() if k != 'population'},
         training_people={k: round(float(np.mean([r['V'][k] for r in res]) * 100), 2) for k in res[0]['V']},
         by_expression={k: {EXPR[e]: round(float(np.concatenate([r['R'][k] for r in res])[yy == e].mean() * 100), 1) for e in range(K)}
                        for k in ('population', 'own_raw|same', 'own_raw|separate', 'fused_take_person|same', 'fused_take_person|separate')},
         per_person={k: [round(float(x), 3) for x in v] for k, v in M.items()})
json.dump(J, open(out, 'w'), indent=1)
f = lambda v: f'{v[0]:+5.1f} [{v[1]:+.1f},{v[2]:+.1f}]'
print(f"== KDEF {J['features']} seed {seed}: population {J['accuracy']['population'][0]:.1f} | population_plus {f(J['gain']['population_plus'])} | take revealed raw {J['accuracy']['take_revealed_raw'][0]:.1f} take {J['accuracy']['take_revealed_take'][0]:.1f}")
for r in REPS:
    print(f"  {r:12s} same {f(J['gain'][f'fused_{r}|same'])}  separate {f(J['gain'][f'fused_{r}|separate'])}  real share {J['survives'][r][0]:5.0f}%  tuned_on_same {f(J['gain'][f'fused_{r}|tuned_on_same'])}  other person {f(J['gain'][f'fused_{r}|other_person'])}  frontal {f(J['frontal_gain'][f'fused_{r}|separate'])}  | own only {J['accuracy'][f'own_{r}|same'][0]:.1f} / {J['accuracy'][f'own_{r}|separate'][0]:.1f} | train-people separate {J['training_people'][f'fused_{r}|separate']:.1f}")
print('  gain over population_plus:', {k: f(v) for k, v in J['gain_over_plus'].items() if 'separate' in k})
