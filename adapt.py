"""Personal shift of the population classifier, learned from a few labelled examples.

Population logits z(x) = W0 x + b0 stay fixed. For one person we add a linear shift D:

    minimise   sum_k CE( z(x_k) + D u(x_k), y_k ) + (lam / 2) ||D||^2

u(x) is the feature map in which the shift is measured, and lam is the precision of a
Gaussian prior on it. The problem is convex; by the representer theorem D lives in the span
of the examples, so only an (examples x classes) matrix is solved for.

    head   u = standardised features plus a constant: ordinary fine-tuning of the weights
           and biases of the classifier, anchored at the population solution
    comp   u = L^(1/2) V' (x - mean) plus the same constant, from the generalised
           eigenproblem S_b v = l S_w v, i.e. a prior learned from other people: shifts along
           directions that separate one person's expressions are cheap, shifts along
           directions in which a person varies while showing one expression are expensive.
           This metric is the only difference from `head`.
"""
from common import RANK, SHRINK, finite
import numpy as np
from scipy.linalg import eigh

LAM = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)


def solve(G, z, Y, lam, steps=4000, tol=3e-5):
    """Batch of problems. G: b,m,m Gram of the examples; z: b,m,k their population logits;
    Y: m,k one-hot labels. Accelerated gradient in the dual with an adaptive restart; a
    problem leaves the batch once its largest optimality residual is below tol."""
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
        t = np.where((r * (new - g)).sum((1, 2), keepdims=True) > 0, 1.0, t)   # restart
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v, g, t = new + (t - 1) / t2 * (new - g), new, t2
        if i % 10 == 9:
            done = np.abs(r).max((1, 2)) < tol
            if done.any():
                out[live[done]], k = g[done], ~done
                live, G, z, L, g, v, t = live[k], G[k], z[k], L[k], g[k], v[k], t[k]
                if len(live) == 0:
                    break
    out[live] = g
    return finite(out)


class Personal:
    """Adaptation of query rows q to example rows R (n x m) with labels y (m)."""

    def __init__(self, U, z, q, R, y, classes):
        key, inv = np.unique(R, axis=0, return_inverse=True)
        self.inv = inv.reshape(-1)
        B = U[key]
        self.G, self.ze, self.Y = B @ B.transpose(0, 2, 1), z[key], np.eye(classes)[y]
        self.k = np.empty(R.shape)
        for a in range(0, len(q), 512):
            s = slice(a, a + 512)
            self.k[s] = np.einsum('nmd,nd->nm', B[self.inv[s]], U[q[s]])
        self.z = z[q]

    def __call__(self, lam):
        g = solve(self.G, self.ze, self.Y, lam)
        return self.z + np.einsum('nm,nmc->nc', self.k, g[self.inv])


def scatter(X, person, expr, take, keep, nuisance):
    """Between-expression and nuisance scatter, both within a person.

    nuisance='all'     everything that changes between a person's photos of one expression
    nuisance='within'  only what changes inside one take (angle or moment)"""
    F, p, e, t = X[keep], person[keep], expr[keep], take[keep]

    def centre(F, key):
        _, g, n = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        g = g.reshape(-1)
        M = np.zeros((len(n), F.shape[1]))
        np.add.at(M, g, F)
        M /= n[:, None]
        return F - M[g], M, len(F) - len(n)
    V, cent, nw = centre(F, np.c_[p, e])
    kp = np.unique(np.c_[p, e], axis=0)[:, :1]
    if nuisance == 'within':
        V, _, nw = centre(F, np.c_[p, e, t])
    C, _, nb = centre(cent, kp)
    return C.T @ C / nb, V.T @ V / nw


def spaces(X, person, expr, take, keep, which):
    """Feature maps fitted on rows `keep` (training people only), evaluated for every row."""
    d = X.shape[1]
    mu, sd = X[keep].mean(0), X[keep].std(0) + 1e-6
    one = np.ones((len(X), 1))
    out = {'head': np.hstack([(X - mu) / sd / np.sqrt(d), one])}
    for name in which:
        if name == 'head':
            continue
        Sb, Sw = scatter(X, person, expr, take, keep, 'within' if name == 'comp_within' else 'all')
        Sw = None if name == 'comp_none' else (1 - SHRINK) * Sw + SHRINK * np.trace(Sw) / d * np.eye(d)
        w, V = eigh(Sb, Sw, subset_by_index=[d - RANK, d - 1])
        T = (X - mu) @ (V * np.sqrt(np.maximum(w, 0)))
        out[name] = np.hstack([finite(T / np.sqrt((T[keep] ** 2).sum(1).mean())), one])
    return out
