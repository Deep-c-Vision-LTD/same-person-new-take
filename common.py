"""Shared pieces: population classifier, projections, example matching, fusion, bootstrap.

Every learned quantity is fitted on training people only.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ['PYTHONWARNINGS'] = 'ignore'          # inherited by worker processes
import warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

RANK, SHRINK = 30, 0.1                            # fixed for every encoder and dataset
CS = (1e-3, 1e-2, 1e-1, 1.0)


def finite(M):
    """Accelerate on macOS raises spurious floating-point warnings in matmul (silenced
    above), so every fitted or projected array is checked explicitly instead."""
    assert np.isfinite(M).all(), 'non-finite values'
    return M


def fit_lr(F, y, C, k):
    mu, sd = F.mean(0), F.std(0) + 1e-6
    m = LogisticRegression(C=C, max_iter=400, tol=1e-3).fit((F - mu) / sd, y)
    assert (m.classes_ == np.arange(k)).all()
    finite(m.coef_)
    return lambda G: finite(m.decision_function((G - mu) / sd))


def discriminant(X, person, expr, keep, within_person=True, between=True):
    """Generalised eigenvectors of between-expression scatter against nuisance scatter.

    within_person=True   a class is one person's expression. The nuisance is what changes
                         between that person's photos of the same expression (another take,
                         another angle or moment); the signal is what changes between the
                         same person's expressions. Identity enters neither.
    within_person=False  ordinary LDA: a class is an expression pooled over people.
    between=False        whitening of the nuisance only (WCCN).
    """
    d = X.shape[1]
    Sb, Sw, nb, nw = np.zeros((d, d)), np.zeros((d, d)), 0, 0
    if within_person:
        for p in np.unique(person[keep]):
            cent = []
            for e in np.unique(expr[keep]):
                V = X[keep[(person[keep] == p) & (expr[keep] == e)]]
                if len(V) == 0:
                    continue
                c = V.mean(0)
                cent.append(c)
                Sw += (V - c).T @ (V - c)
                nw += len(V) - 1
            G = np.array(cent) - np.mean(cent, 0)
            Sb += G.T @ G
            nb += len(cent) - 1
    else:
        cent = np.array([X[keep[expr[keep] == e]].mean(0) for e in np.unique(expr[keep])])
        for c, e in zip(cent, np.unique(expr[keep])):
            V = X[keep[expr[keep] == e]] - c
            Sw += V.T @ V
            nw += len(V) - 1
        G = cent - cent.mean(0)
        Sb, nb = G.T @ G, len(cent) - 1
    Sw /= nw
    Sb /= nb
    Sw = (1 - SHRINK) * Sw + SHRINK * np.trace(Sw) / d * np.eye(d)
    if not between:
        w, V = eigh(Sw)
        return finite(V / np.sqrt(w))
    r = min(RANK, d)
    w, V = eigh(Sb, Sw, subset_by_index=[d - r, d - 1])
    return finite(V * np.sqrt(np.maximum(w, 0)))


def match(X, q, R, W=None, mu=None, centre='global'):
    """Cosine between query rows q and their examples R (n x classes [x shots]).

    centre='global' subtracts the training mean; centre='person' subtracts the mean of the
    person's own examples, which removes identity without any extra photo."""
    A, B = X[q], X[R]                             # n,d   n,k,d
    m = mu[None] if centre == 'global' else B.mean(1)
    A = A - m
    B = B - (m[None] if centre == 'global' else m[:, None])
    if W is not None:
        A, B = A @ W, B @ W
    finite(A), finite(B)
    A = A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-12)
    B = B / np.maximum(np.linalg.norm(B, axis=-1, keepdims=True), 1e-12)
    return np.einsum('nd,nkd->nk', A, B)


def fuse(z, c, y):
    """Two shared weights for population logits z and example similarity c."""
    n = np.arange(len(y))

    def nll(t):
        L = t[0] * z + t[1] * c
        L = L - L.max(1, keepdims=True)
        q = np.exp(L)
        q /= q.sum(1, keepdims=True)
        g = q.copy()
        g[n, y] -= 1
        return -np.log(q[n, y] + 1e-300).mean(), np.array([(g * z).sum(), (g * c).sum()]) / len(y)
    return minimize(nll, [1.0, 1.0], jac=True, method='L-BFGS-B').x


def folds_by_person(group, seed, k=10):
    """k folds of people, balanced on `group` (sex)."""
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.where(group == g)[0]) for g in np.unique(group)])
    return [np.sort(order[i::k]) for i in range(k)]


class Boot:
    """Percentile bootstrap over people (10,000 resamples)."""

    def __init__(self, n, seed=12345):
        self.i = np.random.default_rng(seed).integers(0, n, (10000, n))

    def ci(self, v):
        b = v[self.i].mean(1)
        return [round(float(v.mean()), 2), round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]

    def ratio(self, a, b):
        r = a[self.i].mean(1) / b[self.i].mean(1)
        return [round(float(100 * a.mean() / b.mean()), 1), round(float(100 * np.percentile(r, 2.5)), 1), round(float(100 * np.percentile(r, 97.5)), 1)]
