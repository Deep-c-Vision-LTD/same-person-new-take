#!/usr/bin/env python3
"""CREMA-D with many labels: what does a random split of a person's frames hide?

usage: python3 11_split.py <features.npz> <out.json> [seed]

Published code for personalised models shuffles the single frames of the new person into an
adaptation part and a test part, so almost every test frame has a neighbour from its own
clip among the adaptation frames. Here the same test frames are scored twice, after
fine-tuning on the same NUMBER of labelled frames. A person's clips are dealt into five
parts. Each part in turn is tested (frames at 20% and 80% of each clip) and the examples are
middle frames of as many clips as the other four parts hold:
    clips    exactly the clips of the other four parts: whole clips are held out
    frames   the clips of the tested part themselves, plus clips drawn at random from the
             other four parts until the number is the same
Folds of people, population classifier, fine-tuning and prior are those of 08_adapt.py.
"""
import json
import os
import sys

from common import *                              # noqa: F401,F403
from adapt import LAM, spaces
import numpy as np
from joblib import Parallel, delayed

PARTS, METHODS, COND, GRID = 5, ('head', 'comp'), ('frames', 'clips'), LAM[::2]


def solve_each(G, z, Y, lam, steps=4000, tol=3e-5):
    """adapt.solve with separate labels for every problem of the batch (Y: b,m,k)."""
    out, live = np.zeros_like(z), np.arange(len(z))
    L = (0.5 * np.linalg.eigvalsh(G)[:, -1] + lam)[:, None, None]
    g = np.zeros_like(z)
    v, t = g.copy(), np.ones((len(z), 1, 1))
    for i in range(steps):
        f = z + G @ v
        q = np.exp(f - f.max(2, keepdims=True))
        q /= q.sum(2, keepdims=True)
        r = q - Y + lam * v
        new = v - r / L
        t = np.where((r * (new - g)).sum((1, 2), keepdims=True) > 0, 1.0, t)
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v, g, t = new + (t - 1) / t2 * (new - g), new, t2
        if i % 10 == 9:
            done = np.abs(r).max((1, 2)) < tol
            if done.any():
                out[live[done]], k = g[done], ~done
                live, G, z, Y, L, g, v, t = live[k], G[k], z[k], Y[k], L[k], g[k], v[k], t[k]
                if len(live) == 0:
                    break
    out[live] = g
    return finite(out)


def main(path, out, seed):
    D = np.load(path)
    EX = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']
    ppl, sen = np.unique(D['actor']), np.unique(D['sentence'])
    P, E = np.searchsorted(ppl, D['actor']), np.array([EX.index(e) for e in D['emotion']])
    S, V = np.searchsorted(sen, D['sentence']), D['frame'].astype(int)
    X = D['X'].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    N, K, MID, ENDS, ALL = len(ppl), len(EX), 2, (0, 4), (0, 2, 4)
    IDX = np.full((N, K, len(sen), 5), -1)
    IDX[P, E, S, V] = np.arange(len(X))
    full = (IDX[:, :, :, list(ALL)] >= 0).all((1, 3))

    def rows(ps, v):
        return np.where(np.isin(P, ps) & np.isin(V, v) & full[P, S])[0]

    def problems(p):
        """for every part: test rows, and example rows of the two conditions"""
        rng = np.random.default_rng([seed, p])
        c = np.array([(e, s) for s in np.where(full[p])[0] for e in range(K)])
        part = np.empty(len(c), int)
        part[rng.permutation(len(c))] = np.arange(len(c)) % PARTS
        for j in range(PARTS):
            t, o = np.where(part == j)[0], np.where(part != j)[0]
            f = np.concatenate([t, rng.choice(o, len(o) - len(t), replace=False)])
            mid = lambda i: IDX[p, c[i, 0], c[i, 1], MID]
            test = np.concatenate([IDX[p, c[t, 0], c[t, 1], v] for v in ENDS])
            assert len(f) == len(o) and np.isin(t, f).all() and not np.isin(t, o).any()
            yield test, dict(frames=mid(f), clips=mid(o))

    def run(U, z, ps, cond, lams):
        """hits per lambda, for every test row of the people ps"""
        B, H = {}, {l: [] for l in lams}
        who = []
        for p in ps:
            for test, ex in problems(p):
                B.setdefault(len(ex[cond]), []).append((test, ex[cond]))
        for m, group in B.items():
            R = np.array([r for _, r in group])
            F, Y = U[R], np.eye(K)[E[R]]
            G = F @ F.transpose(0, 2, 1)
            who += [P[t] for t, _ in group]
            for l in lams:
                g = solve_each(G, z[R], Y, l)
                H[l] += [(z[t] + (U[t] @ F[i].T) @ g[i]).argmax(1) == E[t] for i, (t, _) in enumerate(group)]
        return np.concatenate(who), {l: np.concatenate(h) for l, h in H.items()}

    def fold(te, rs):
        tr = np.setdiff1d(np.arange(N), te)
        rng = np.random.default_rng(rs)
        parts = np.array_split(rng.permutation(tr), 5)
        a, b = rows(np.setdiff1d(tr, parts[0]), ALL), rows(parts[0], ENDS)
        C0 = max(CS, key=lambda C: ((fit_lr(X[a], E[a], C, K)(X[b]).argmax(1) == E[b]).mean(), -C))
        val = {}
        for h in parts[:2]:
            a = rows(np.setdiff1d(tr, h), ALL)
            z, U = fit_lr(X[a], E[a], C0, K)(X), spaces(X, P, E, S, a, METHODS)
            for m in METHODS:
                for c in COND:
                    for l, v in run(U[m], z, h, c, GRID)[1].items():
                        val.setdefault((m, c, l), []).append(v.mean())
        a = rows(tr, ALL)
        z, U, q = fit_lr(X[a], E[a], C0, K)(X), spaces(X, P, E, S, a, METHODS), rows(te, ENDS)
        R, best = {'population': (P[q], z[q].argmax(1) == E[q])}, {}
        for m in METHODS:
            for c in COND:
                best[f'{m}|{c}'] = l = max(GRID, key=lambda l: (np.mean(val[m, c, l]), l))
                who, h = run(U[m], z, te, c, (l,))
                assert len(who) == len(q)
                R[f'{m}|{c}'] = (who, h[l])
        return R, best, C0

    res = Parallel(n_jobs=int(os.environ.get('NJ', 5)))(delayed(fold)(f, 1000 * seed + k) for k, f in enumerate(folds_by_person(np.zeros(N), seed)))
    M = {}
    for k in res[0][0]:
        who, hit = (np.concatenate([r[0][k][i] for r in res]) for i in (0, 1))
        M[k] = np.array([hit[who == p].mean() for p in np.unique(who)]) * 100
    B = Boot(len(M['population']))
    g = {k: v - M['population'] for k, v in M.items() if k != 'population'}
    J = dict(features=os.path.basename(path), seed=seed, people=len(M['population']), n_test=int(len(who)),
             labels=[int(x) for x in np.unique([len(ex['clips']) for p in range(N) for _, ex in problems(p)])],
             gain={k: B.ci(v) for k, v in g.items()}, frames_minus_clips={m: B.ci(M[f'{m}|frames'] - M[f'{m}|clips']) for m in METHODS},
             share={m: B.ratio(g[f'{m}|clips'], g[f'{m}|frames']) for m in METHODS}, lam=[r[1] for r in res], C=[r[2] for r in res],
             per_person={k: [round(float(x), 3) for x in v] for k, v in M.items()})
    json.dump(J, open(out, 'w'), indent=1)
    f = lambda v: f'{v[0]:+5.1f} [{v[1]:+.1f},{v[2]:+.1f}]'
    print(f"== CREMA-D many labels {J['features']} seed {seed}: {J['people']} people, {J['n_test']} test frames, {J['labels']} labelled frames, population {M['population'].mean():.1f}")
    for m in METHODS:
        print(f"  {m:5s} random frame split {f(J['gain'][m + '|frames'])}  whole clips held out {f(J['gain'][m + '|clips'])}  difference {f(J['frames_minus_clips'][m])}  share {J['share'][m][0]:.0f}%  lam {[(r[1][m + '|frames'], r[1][m + '|clips']) for r in res][:4]}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
