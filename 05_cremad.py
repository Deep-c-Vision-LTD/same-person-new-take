#!/usr/bin/env python3
"""CREMA-D: the same comparison on video, with the method fixed beforehand on KDEF.

usage: python3 05_cremad.py <features.npz> <out.json> [seed]

A take is one clip (one actor, one sentence, one emotion). Every actor says the same
sentences in all six emotions, so a sentence plays the role a series plays in KDEF.
Example = the MIDDLE frame of a clip; the six examples always come from one sentence.
Test    = the frames at 20% and 80% of a clip. Every test frame is scored
    same      with the six examples of its own sentence: the true one is the same clip
    separate  with the six examples of another sentence (all other sentences, averaged)
Sentence IEO is left out because only it was recorded at several intensities.
"""
import json
import os
import sys

from common import *                              # noqa: F401,F403
import numpy as np
from joblib import Parallel, delayed

path, out = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
D = np.load(path)
EXPR = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']
actors, sents = np.unique(D['actor']), np.unique(D['sentence'])
P, S = np.searchsorted(actors, D['actor']), np.searchsorted(sents, D['sentence'])
E = np.array([EXPR.index(e) for e in D['emotion']])
T = D['frame'].astype(int)                        # 0 = 20%, 2 = 50%, 4 = 80%
X = D['X'].astype(np.float64)
X /= np.linalg.norm(X, axis=1, keepdims=True)
N, NS, K, MID, ENDS = len(actors), len(sents), 6, 2, (0, 4)
IDX = np.full((N, K, NS, 5), -1)
IDX[P, E, S, T] = np.arange(len(X))
full = (IDX[:, :, :, [0, 2, 4]] >= 0).all((1, 3))  # actor x sentence with all six emotions
COND = ('same', 'separate')
REPS = {'raw': 'none', 'lda': 'lda', 'wccn': 'wccn', 'take': 'take'}
CEN = {'raw': 'global', 'lda': 'global', 'wccn': 'person', 'take': 'global'}
ALT = 10                                          # other sentences used per test frame


def rows(ps, frames):
    return np.where(np.isin(P, ps) & np.isin(T, frames) & full[P, S])[0]


def alternatives(q, n):
    """n other complete sentences of the same actor for every query (cyclic, no chance)."""
    R = np.empty((len(q), n), int)
    for i, r in enumerate(q):
        o = np.setdiff1d(np.where(full[P[r]])[0], S[r])
        o = np.roll(o, -(S[r] % len(o)))
        R[i] = np.resize(o, n)
    return R


def projections(ps):
    i = rows(ps, (0, 2, 4))
    return {'none': None, 'lda': discriminant(X, P, E, i, within_person=False),
            'wccn': discriminant(X, P, E, i, between=False), 'take': discriminant(X, P, E, i)}


def score(q, W, mu, ctr, cond, alt, person=None):
    """n x K for 'same'; n x ALT x K for 'separate'"""
    pp = P[q] if person is None else person
    if cond == 'same':
        return match(X, q, IDX[pp, :, S[q], MID], W, mu, ctr)
    return np.stack([match(X, q, IDX[pp, :, alt[:, j], MID], W, mu, ctr) for j in range(alt.shape[1])], 1)


def pooled(q, W, mu, sets):
    """examples averaged into one prototype per emotion; sets: n x K x shots row indices"""
    A = (X[q] - mu) @ W
    B = (X[sets] - mu).mean(2) @ W
    A /= np.linalg.norm(A, axis=-1, keepdims=True)
    B /= np.linalg.norm(B, axis=-1, keepdims=True)
    return np.einsum('nd,nkd->nk', finite(A), finite(B))


BUDGET = {f'frames_{k}': ('f', k) for k in (1, 2, 3)}
BUDGET.update({f'takes_{k}': ('t', k) for k in (1, 2, 3, 5, 10)})
FRAMES = {1: (2,), 2: (0, 4), 3: (0, 2, 4)}


def example_sets(q, alt, kind, k):
    if kind == 'f':                               # k frames of ONE other take
        return np.stack([IDX[P[q], :, alt[:, 0], f] for f in FRAMES[k]], 2)
    return np.stack([IDX[P[q], :, alt[:, j], MID] for j in range(k)], 2)   # one frame of k takes


def fold(te, rs):
    tr = np.setdiff1d(np.arange(N), te)
    rng = np.random.default_rng(rs)
    al = (0, 2, 4)
    q_tr, q_te = rows(tr, ENDS), rows(te, ENDS)
    y_tr, y_te = E[q_tr], E[q_te]
    a_tr, a_te = alternatives(q_tr, ALT), alternatives(q_te, ALT)
    pos = np.full(len(X), -1)
    pos[q_tr] = np.arange(len(q_tr))
    parts = np.array_split(rng.permutation(tr), 5)
    # C is picked on the first inner fold, then used everywhere
    g, h = np.setdiff1d(tr, parts[0]), parts[0]
    a, b = rows(g, al), rows(h, ENDS)
    acc = {C: (fit_lr(X[a], E[a], C, K)(X[b]).argmax(1) == E[b]).mean() for C in CS}
    C0 = max(CS, key=lambda C: (acc[C], -C))
    z_tr = np.zeros((len(q_tr), K))
    cs = {r: {'same': np.zeros((len(q_tr), K)), 'separate': np.zeros((len(q_tr), K))} for r in REPS}
    cb = {k: np.zeros((len(q_tr), K)) for k in BUDGET}
    cp = np.zeros((len(q_tr), K))
    for h in parts:
        g = np.setdiff1d(tr, h)
        a, b = rows(g, al), rows(h, ENDS)
        j = pos[b]
        z_tr[j] = fit_lr(X[a], E[a], C0, K)(X[b])
        W, mu = projections(g), X[a].mean(0)
        for r, w in REPS.items():
            cs[r]['same'][j] = score(b, W[w], mu, CEN[r], 'same', None)
            cs[r]['separate'][j] = score(b, W[w], mu, CEN[r], 'separate', a_tr[j][:, :1])[:, 0]
        for k, (kind, n) in BUDGET.items():
            cb[k][j] = pooled(b, W['take'], mu, example_sets(b, a_tr[j], kind, n))
        m = rows(g, (MID,))
        XX = np.vstack([X, [X[m[E[m] == e]].mean(0) for e in range(K)]])
        cp[j] = match(XX, b, np.tile(np.arange(len(X), len(X) + K), (len(b), 1)), W['take'], mu)
    i = rows(tr, al)
    z = fit_lr(X[i], E[i], C0, K)(X[q_te])
    W, mu = projections(tr), X[i].mean(0)
    other = np.empty(len(q_te), int)
    for n, r in enumerate(q_te):
        other[n] = rng.choice([p for p in te if p != P[r] and full[p, a_te[n]].all()] or [p for p in tr if full[p].all()])
    R = {'population': (z.argmax(1) == y_te).astype(float)}
    m = rows(tr, (MID,))
    XX = np.vstack([X, [X[m[E[m] == e]].mean(0) for e in range(K)]])
    t = fuse(z_tr, cp, y_tr)
    R['population_plus'] = ((t[0] * z + t[1] * match(XX, q_te, np.tile(np.arange(len(X), len(X) + K), (len(q_te), 1)), W['take'], mu)).argmax(1) == y_te).astype(float)
    V = {'population': (z_tr.argmax(1) == y_tr).mean()}
    for r, w in REPS.items():
        for c in COND:
            t = fuse(z_tr, cs[r][c], y_tr)
            s = score(q_te, W[w], mu, CEN[r], c, a_te)
            if c == 'same':
                R[f'own_{r}|same'] = (s.argmax(1) == y_te).astype(float)
                R[f'fused_{r}|same'] = ((t[0] * z + t[1] * s).argmax(1) == y_te).astype(float)
            else:
                R[f'own_{r}|separate'] = (s.argmax(2) == y_te[:, None]).mean(1)
                R[f'fused_{r}|separate'] = ((t[0] * z[:, None] + t[1] * s).argmax(2) == y_te[:, None]).mean(1)
                o = score(q_te, W[w], mu, CEN[r], c, a_te, other)
                R[f'fused_{r}|other_person'] = ((t[0] * z[:, None] + t[1] * o).argmax(2) == y_te[:, None]).mean(1)
            V[f'fused_{r}|{c}'] = ((t[0] * z_tr + t[1] * cs[r][c]).argmax(1) == y_tr).mean()
    for k, (kind, n) in BUDGET.items():
        t = fuse(z_tr, cb[k], y_tr)
        hit = []
        for shift in range(ALT):                  # every other take is used first once
            s = pooled(q_te, W['take'], mu, example_sets(q_te, np.roll(a_te, -shift, 1), kind, n))
            hit.append((t[0] * z + t[1] * s).argmax(1) == y_te)
        R[f'budget_{k}'] = np.mean(hit, 0)
    # expression held fixed: own clip against one other clip (chance 50%)
    for r in ('raw', 'take'):
        two = np.stack([IDX[P[q_te], E[q_te], S[q_te], MID], IDX[P[q_te], E[q_te], a_te[:, 0], MID]], 1)
        R[f'take_revealed_{r}'] = (match(X, q_te, two, W[REPS[r]], mu).argmax(1) == 0).astype(float)
    return dict(p=P[q_te], y=y_te, R=R, V=V, C=C0)


res = Parallel(n_jobs=int(os.environ.get('NJ', 10)))(
    delayed(fold)(f, 1000 * seed + k) for k, f in enumerate(folds_by_person(np.zeros(N), seed)))
who, yy = (np.concatenate([r[k] for r in res]) for k in ('p', 'y'))
used = np.unique(who)
B = Boot(len(used))
M = {k: np.array([np.concatenate([r['R'][k] for r in res])[who == p].mean() for p in used]) * 100 for k in res[0]['R']}
base = M['population']
J = dict(features=os.path.basename(path), seed=seed, n_test=int(len(who)), people=int(len(used)), sentences=list(map(str, sents)),
         complete_sentences=int(full.sum()), C=[r['C'] for r in res],
         accuracy={k: B.ci(v) for k, v in M.items()},
         gain={k: B.ci(v - base) for k, v in M.items() if k != 'population' and 'revealed' not in k},
         gain_over_plus={k: B.ci(M[k] - M['population_plus']) for k in ('fused_take|same', 'fused_take|separate')},
         method_over_raw=B.ci(M['fused_take|separate'] - M['fused_raw|separate']),
         survives={r: B.ratio(M[f'fused_{r}|separate'] - base, M[f'fused_{r}|same'] - base) for r in REPS},
         same_minus_separate={f'{t}_{r}': B.ci(M[f'{t}_{r}|same'] - M[f'{t}_{r}|separate']) for r in REPS for t in ('own', 'fused')},
         takes_minus_frames={k: B.ci(M[f'budget_takes_{k}'] - M[f'budget_frames_{k}']) for k in (2, 3)},
         training_people={k: round(float(np.mean([r['V'][k] for r in res]) * 100), 2) for k in res[0]['V']},
         by_expression={k: {EXPR[e]: round(float(np.concatenate([r['R'][k] for r in res])[yy == e].mean() * 100), 1) for e in range(K)}
                        for k in ('population', 'fused_take|same', 'fused_take|separate')},
         per_person={k: [round(float(x), 3) for x in v] for k, v in M.items()})
json.dump(J, open(out, 'w'), indent=1)
f = lambda v: f'{v[0]:+5.1f} [{v[1]:+.1f},{v[2]:+.1f}]'
print(f"== CREMA-D {J['features']} seed {seed}: {J['people']} actors, {J['n_test']} test frames | population {J['accuracy']['population'][0]:.1f} | population_plus {f(J['gain']['population_plus'])} | take revealed raw {J['accuracy']['take_revealed_raw'][0]:.1f} take {J['accuracy']['take_revealed_take'][0]:.1f}")
for r in REPS:
    print(f"  {r:6s} same {f(J['gain'][f'fused_{r}|same'])}  separate {f(J['gain'][f'fused_{r}|separate'])}  real share {J['survives'][r][0]:5.0f}%  other person {f(J['gain'][f'fused_{r}|other_person'])}  | own only {J['accuracy'][f'own_{r}|same'][0]:.1f} / {J['accuracy'][f'own_{r}|separate'][0]:.1f}")
print('  over population_plus:', f(J['gain_over_plus']['fused_take|separate']), '| method over raw, separate:', f(J['method_over_raw']))
print('  budget gains:', {k[7:]: J['gain'][k][0] for k in J['gain'] if k.startswith('budget')}, '| takes minus frames:', {k: f(v) for k, v in J['takes_minus_frames'].items()})
