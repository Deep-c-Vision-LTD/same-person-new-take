#!/usr/bin/env python3
"""The complete analysis of the letter, for one dataset, one encoder and one division into folds.

usage: python3 run.py <kdef|cremad> <features.npz> <out.json> [seed]

A take is one performance of one expression. Takes come in series: a KDEF series, or a
CREMA-D sentence. All examples of one expression set come from one series (or, for a budget
of k takes, from k series that are the same for every expression).

example sets, always scored on the same test images
    same            one image per expression from the test image's own series
    separate        the same from another series; every other complete series in turn, averaged
    other           the same from another person's series (never the test person)
    frames_k        k frames of one other take per expression
    takes_k         one frame from each of k other takes, at the frame positions of frames_k
                    for k = 1, 2, 3 (so only the number of takes differs), middle frames for 5, 10
    many_frames     CREMA-D: middle frames of 80% of the person's clips, tested clips included
    many_clips      the same number of labels, tested clips held out
methods
    raw, proj       cosine similarity to the examples, fused with the population logits by two
                    weights; in the encoder's space, or in the space of `comp`
    centre          population classifier on features minus the mean of the example set; the
                    labels of the examples are not used
    head            fine-tuning of the classifier weights and biases, anchored at the
                    population solution
    comp            the same with the compensated prior
    comp_within     comp with the nuisance measured inside takes only
    comp_none       comp without compensation
Everything is fitted and tuned on training people. Penalties of the population classifier are
stated per training image, so that they mean the same on datasets of different size.
"""
import json
import os
import sys
from types import SimpleNamespace

from common import RANK, SHRINK, finite, folds_by_person, fuse      # sets the thread limits first
from adapt import LAM, scatter
import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression

STRENGTH = (0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)    # scikit-learn's C times the number of training images
COARSE = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)  # lam for sets of more than one image per expression
SHIFT = ('head', 'comp', 'comp_within', 'comp_none')
FRAMES = {1: (2,), 2: (0, 4), 3: (0, 2, 4)}
PARTS = 5


def load(ds, path):
    D = np.load(path)
    X = D['X'].astype(np.float64)
    if ds == 'kdef':
        if 'fer_labels' in D.files:
            X = X[:, :-len(D['fer_labels'])]
        o = SimpleNamespace(expr=['AF', 'AN', 'DI', 'HA', 'NE', 'SA', 'SU'], mid=2, ends=(1, 3), all=(1, 2, 3), budgets=())
        who, e, use = D['person'], D['expr'], ~D['blank']
        o.S, o.V = (D['series'] == 'B').astype(int), np.array([['FL', 'HL', 'S', 'HR', 'FR'].index(a) for a in D['angle']])
    else:
        o = SimpleNamespace(expr=['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD'], mid=2, ends=(0, 4), all=(0, 2, 4),
                            budgets=[('frames', k) for k in (1, 2, 3)] + [('takes', k) for k in (1, 2, 3, 5, 10)])
        who, e, use = D['actor'], D['emotion'], np.ones(len(X), bool)
        o.S, o.V = np.unique(D['sentence'], return_inverse=True)[1], D['frame'].astype(int)
    o.ds, o.use = ds, use
    o.names, o.P = np.unique(who, return_inverse=True)
    o.E = np.array([o.expr.index(x) for x in e])
    o.X = X / np.linalg.norm(X, axis=1, keepdims=True)
    o.N, o.K = len(o.names), len(o.expr)
    o.IDX = np.full((o.N, o.K, o.S.max() + 1, 5), -1)
    o.IDX[o.P[use], o.E[use], o.S[use], o.V[use]] = np.where(use)[0]
    need = [o.mid] if ds == 'kdef' else list(o.all)
    o.full = (o.IDX[:, :, :, need] >= 0).all((1, 3))            # person x series, complete
    o.group = np.array([n[0] for n in o.names]) if ds == 'kdef' else np.zeros(o.N)
    M = np.full((o.N, o.full.shape[1], o.X.shape[1]), np.nan)   # mean of the example set of a series
    for p, s in zip(*np.where(o.full)):
        M[p, s] = o.X[o.IDX[p, :, s, o.mid]].mean(0)
    o.M = M
    o.first = np.full(o.full.shape, -1)
    for p, s in zip(*np.where(o.full)):
        o.first[p, s] = others(o, p, s)[0]
    return o


def rows(o, people, views):
    return np.where(np.isin(o.P, people) & np.isin(o.V, views) & o.use & o.full[o.P, o.S])[0]


def others(o, p, s):
    """complete series of person p other than s, in cyclic order from s, so that over all s
    every series is equally often the first, the second, ..."""
    c = np.where(o.full[p])[0]
    i = np.searchsorted(c, s)
    return np.r_[c[i + 1:], c[:i]]


# ---- example sets: lists of (position in q, example rows), grouped by set size ----------------

def example_sets(o, q, kind, k=1, first=False, wrong=None):
    """first=True keeps one set per test image (for tuning)."""
    out, series = {}, np.c_[o.P[q], o.S[q]]
    for p, s in np.unique(series, axis=0):
        at, t = np.where((series == (p, s)).all(1))[0], others(o, p, s)
        if kind == 'same':
            L = [o.IDX[p, :, s, o.mid]]
        elif kind == 'separate':
            L = [o.IDX[p, :, a, o.mid] for a in t]
        elif kind == 'other':
            L = [o.IDX[wrong[p, s], :, a, o.mid] for a in t]
        elif kind == 'frames':
            L = [np.concatenate([o.IDX[p, :, a, f] for f in FRAMES[k]]) for a in t]
        elif kind == 'takes' and k < len(t):
            at_frame = FRAMES.get(k, (o.mid,) * k)
            L = [np.concatenate([o.IDX[p, :, t[(j + i) % len(t)], at_frame[i]] for i in range(k)]) for j in range(len(t))]
        else:                                                    # all other takes of the person
            L = [np.concatenate([o.IDX[p, :, a, o.mid] for a in t])]
        L = np.array(L[:1] if first else L)
        assert (L >= 0).all()
        out.setdefault(L.shape[1], []).append((np.repeat(at, len(L)), np.tile(L, (len(at), 1))))
    return [tuple(map(np.concatenate, zip(*g))) for g in out.values()]


def wrong_people(o, people, rng):
    """for every series of the given people one other person of the same group who has the other series"""
    w = {}
    for p in people:
        for s in np.where(o.full[p])[0]:
            w[p, s] = rng.choice([a for a in people if a != p and o.full[a, others(o, p, s)].all()])
    return w


def many_labels(o, q, held_out, seed):
    """the clips of a person are dealt into five parts; a test image is scored with labels on the
    middle frames of as many clips as the four parts without it hold"""
    out, pos = {}, np.full(len(o.X), -1)
    pos[q] = np.arange(len(q))
    for p in np.unique(o.P[q]):
        rng = np.random.default_rng([seed, p])
        c = np.array([(e, s) for s in np.where(o.full[p])[0] for e in range(o.K)])
        part = np.empty(len(c), int)
        part[rng.permutation(len(c))] = np.arange(len(c)) % PARTS
        for j in range(PARTS):
            t, r = np.where(part == j)[0], np.where(part != j)[0]
            ex = r if held_out else np.concatenate([t, rng.choice(r, len(r) - len(t), replace=False)])
            assert len(ex) == len(r) and np.isin(t, ex).all() != held_out and np.isin(t, ex).any() != held_out
            at = pos[np.concatenate([o.IDX[p, c[t, 0], c[t, 1], v] for v in o.ends])]
            R = o.IDX[p, c[ex, 0], c[ex, 1], o.mid]
            assert (at >= 0).all() and (R >= 0).all()
            out.setdefault(len(R), []).append((at, np.tile(R, (len(at), 1))))
    return [tuple(map(np.concatenate, zip(*g))) for g in out.values()]


# ---- models -----------------------------------------------------------------------------------

class Logistic:
    """multinomial logistic regression on standardised features, warm-started from the last fit"""

    def __init__(self, F, y):
        self.mu, self.sd, self.y = F.mean(0), F.std(0) + 1e-6, y
        self.F, self.m = (F - self.mu) / self.sd, LogisticRegression(tol=1e-4, max_iter=3000, warm_start=True)

    def __call__(self, strength):
        m = self.m.set_params(C=strength / len(self.y)).fit(self.F, self.y)
        assert (m.classes_ == np.arange(self.y.max() + 1)).all()
        return finite(m.coef_ / self.sd), m.intercept_ - (m.coef_ / self.sd) @ self.mu


logits = lambda f, F: finite(F @ f[0].T + f[1])


def crossfit(o, F, tr, parts):
    """strength chosen by cross-validation over training people (accuracy on their test views);
    strengths are tried from the strongest penalty on until the accuracy has fallen twice.
    Returns the strength, the out-of-fold logits of the training people and the final model"""
    fits, z, acc = [Logistic(F[i], o.E[i]) for i in (rows(o, np.setdiff1d(tr, h), o.all) for h in parts)], {}, {}
    for c in STRENGTH:
        z[c], hit = np.full((len(F), o.K), np.nan), []
        for fit, h in zip(fits, parts):
            a, b, f = rows(o, h, o.all), rows(o, h, o.ends), fit(c)
            z[c][a] = logits(f, F[a])
            hit.append((z[c][b].argmax(1) == o.E[b]).mean())
        acc[c] = np.mean(hit)
        last = list(acc.values())
        if len(last) > 2 and max(last[-2:]) < max(last[:-2]):
            break
    best = max(acc, key=lambda c: (acc[c], -c))
    i = rows(o, tr, o.all)
    return best, z[best], Logistic(F[i], o.E[i])(best)


def feature_maps(o, i, a):
    """u(x) of the four fine-tuning variants for rows a, fitted on rows i"""
    X, d = o.X, o.X.shape[1]
    mu, sd, one = X[i].mean(0), X[i].std(0) + 1e-6, np.ones((len(a), 1))
    Sb, Sw = scatter(X, o.P, o.E, o.S, i, 'all')
    Si = scatter(X, o.P, o.E, o.S, i, 'within')[1]
    U = {'head': np.hstack([(X[a] - mu) / sd / np.sqrt(d), one])}
    for name, W in (('comp', Sw), ('comp_within', Si), ('comp_none', None)):
        W = None if W is None else (1 - SHRINK) * W + SHRINK * np.trace(W) / d * np.eye(d)
        w, V = eigh(Sb, W, subset_by_index=[d - RANK, d - 1])
        T = V * np.sqrt(np.maximum(w, 0))
        U[name] = np.hstack([finite((X[a] - mu) @ T) / np.sqrt((((X[i] - mu) @ T) ** 2).sum(1).mean()), one])
    unit = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    G = {m: finite(u @ u.T) for m, u in U.items()}
    G['raw'], G['proj'] = (finite(A @ A.T) for A in (unit(X[a] - mu), unit(U['comp'][:, :-1])))
    return G                                                      # Gram matrices over rows a


def solve_each(G, z, Y, lam, steps=4000, tol=3e-5):
    """adapt.solve with separate labels for every problem of the batch.
    G: b,m,m   z: b,m,k population logits of the examples   Y: b,m,k one-hot labels"""
    out, live = np.zeros_like(z), np.arange(len(z))
    L = (0.5 * np.linalg.eigvalsh(G)[:, -1] + lam)[:, None, None]
    g = np.zeros_like(z)
    v, t = g.copy(), np.ones((len(z), 1, 1))
    for i in range(steps):
        f = z + G @ v
        p = np.exp(f - f.max(2, keepdims=True))
        p /= p.sum(2, keepdims=True)
        r = p - Y + lam * v
        new = v - r / L
        t = np.where((r * (new - g)).sum((1, 2), keepdims=True) > 0, 1.0, t)     # restart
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


def shift_hits(o, q, groups, G, loc, z, lams):
    """share of its example sets with which every test image is classified correctly, per lam"""
    H, n = {l: np.zeros(len(q)) for l in lams}, np.zeros(len(q))
    for at, R in groups:
        key, inv = np.unique(R, axis=0, return_inverse=True)
        inv, r = inv.reshape(-1), loc[key]
        assert (r >= 0).all() and (loc[q] >= 0).all()
        A, Y, k = G[r[:, :, None], r[:, None, :]], np.eye(o.K)[o.E[key]], G[loc[q[at]][:, None], loc[R]]
        n += np.bincount(at, minlength=len(q))
        for l in lams:
            g = solve_each(A, z[key], Y, l)
            ok = (z[q[at]] + np.einsum('nm,nmc->nc', k, g[inv])).argmax(1) == o.E[q[at]]
            H[l] += np.bincount(at, weights=ok, minlength=len(q))
    assert (n > 0).all()
    return {l: h / n for l, h in H.items()}


def mean_hits(q, at, ok):
    return np.bincount(at, weights=ok, minlength=len(q)) / np.bincount(at, minlength=len(q))


# ---- one fold of people -------------------------------------------------------------------------

def fold(o, te, rs, seed):
    X, E, K = o.X, o.E, o.K
    tr = np.setdiff1d(np.arange(o.N), te)
    rng = np.random.default_rng(rs)
    parts = np.array_split(rng.permutation(tr), 5)
    q = rows(o, te, o.ends)
    y = E[q]
    R, info = {}, {}

    # population classifier, and the same on centred features
    info['strength'], zt, f = crossfit(o, X, tr, parts)
    z = np.full((len(X), K), np.nan)
    a = rows(o, te, o.all)
    z[a] = logits(f, X[a])
    R['population'] = (z[q].argmax(1) == y).astype(float)
    wrong = wrong_people(o, te, rng)
    for c in ('same', 'separate'):
        ref = o.S if c == 'same' else np.where(o.full[o.P, o.S], o.first[o.P, o.S], 0)
        info[f'strength_centre_{c}'], _, f = crossfit(o, X - o.M[o.P, ref], tr, parts)
        for cond in ('same',) if c == 'same' else ('separate', 'other'):
            (at, S), = example_sets(o, q, cond, wrong=wrong)
            R[f'centre|{cond}'] = mean_hits(q, at, logits(f, X[q[at]] - X[S].mean(1)).argmax(1) == y[at])

    # tuning on training people
    val, sim, lab, zs = {}, {}, {}, {}
    for n, h in enumerate(parts):
        a, b = rows(o, h, o.all), rows(o, h, o.ends)
        loc = np.full(len(X), -1)
        loc[a] = np.arange(len(a))
        G = feature_maps(o, rows(o, np.setdiff1d(tr, h), o.all), a)
        w = wrong_people(o, h, rng)
        for c in ('same', 'separate', 'other'):
            g = example_sets(o, b, c, first=True, wrong=w)
            for m in SHIFT:
                for l, v in shift_hits(o, b, g, G[m], loc, zt, LAM).items():
                    val.setdefault((m, c, l), []).append(v.mean())
            (at, S), = g
            for m in ('raw', 'proj'):
                sim.setdefault((m, c), []).append(G[m][loc[b[at]][:, None], loc[S]])
            lab.setdefault(c, []).append(E[b[at]]), zs.setdefault(c, []).append(zt[b[at]])
        if o.budgets and n < 2:
            sets = {f'{kind}_{k}': example_sets(o, b, kind, k, first=True) for kind, k in o.budgets}
            sets.update(many_frames=many_labels(o, b, False, seed), many_clips=many_labels(o, b, True, seed))
            for c, g in sets.items():
                for m in ('head', 'comp'):
                    for l, v in shift_hits(o, b, g, G[m], loc, zt, COARSE).items():
                        val.setdefault((m, c, l), []).append(v.mean())
    best = {(m, c): max([l for (a, b, l) in val if (a, b) == (m, c)], key=lambda l: (np.mean(val[m, c, l]), l)) for m, c in {k[:2] for k in val}}
    info['lam'] = {f'{m}|{c}': l for (m, c), l in sorted(best.items())}

    # test people
    a = rows(o, te, o.all)
    loc = np.full(len(X), -1)
    loc[a] = np.arange(len(a))
    G = feature_maps(o, rows(o, tr, o.all), a)
    for c in ('same', 'separate', 'other'):
        g = example_sets(o, q, c, wrong=wrong)
        (at, S), = g
        for m in SHIFT:
            for tuned in (c,) if c != 'other' else ('separate', 'other'):
                l = best[m, tuned]
                R[f'{m}|{c}' + ('_trusted' if tuned != c else '')] = shift_hits(o, q, g, G[m], loc, z, (l,))[l]
        for m in ('raw', 'proj'):
            s = G[m][loc[q[at]][:, None], loc[S]]
            for tuned in (c,) if c != 'other' else ('separate', 'other'):
                t = fuse(np.concatenate(zs[tuned]), np.concatenate(sim[m, tuned]), np.concatenate(lab[tuned]))
                R[f'{m}|{c}' + ('_trusted' if tuned != c else '')] = mean_hits(q, at, (t[0] * z[q[at]] + t[1] * s).argmax(1) == y[at])
            if c == 'separate':       # expression held fixed: is the own take's example the more similar one?
                own = G[m][loc[q], loc[o.IDX[o.P[q], y, o.S[q], o.mid]]]
                R[f'take_revealed|{m}'] = mean_hits(q, at, own[at] > s[np.arange(len(at)), y[at]])
    if o.budgets:
        sets = {f'{kind}_{k}': example_sets(o, q, kind, k) for kind, k in o.budgets}
        sets.update(many_frames=many_labels(o, q, False, seed), many_clips=many_labels(o, q, True, seed))
        info['labels'] = sorted({int(S.shape[1]) for _, S in sets['many_clips']})
        for c, g in sets.items():
            for m in ('head', 'comp'):
                l = best[m, c]
                R[f'{m}|{c}'] = shift_hits(o, q, g, G[m], loc, z, (l,))[l]
    return dict(p=o.P[q], R=R, info=info)


def main(ds, path, out, seed=0, jobs=10, only=None):
    o = load(ds, path)
    F = list(enumerate(folds_by_person(o.group, seed)))
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, 1000 * seed + k, seed) for k, te in (F if only is None else F[:only]))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    J = dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who),
             complete_series=int(o.full.sum()), chosen=[r['info'] for r in res], per_person=per)
    json.dump(J, open(out, 'w'), indent=1)
    return J


if __name__ == '__main__':
    J = main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(os.environ.get('NJ', 10)))
    print(f"{J['dataset']} {J['features']} seed {J['seed']}: {J['people']} people, {J['n_test']} test images, written to {sys.argv[3]}")
