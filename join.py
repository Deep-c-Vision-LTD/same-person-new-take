#!/usr/bin/env python3
"""Features of several encoders side by side, for a stronger population classifier.

usage: python3 join.py <out.npz> <features_1.npz> <features_2.npz> ...
Every encoder's feature vector is scaled to unit length first, so all have the same weight.
"""
import sys

import numpy as np

out, D = sys.argv[1], [np.load(p) for p in sys.argv[2:]]
keys = [k for k in D[0].files if k not in ('X', 'fer_labels', 'gray')]
assert all((d[k] == D[0][k]).all() for d in D for k in keys)


def unit(d):
    X = d['X'].astype(np.float64)
    if 'fer_labels' in d.files:                       # the last columns are the encoder's own expression scores
        X = X[:, :-len(d['fer_labels'])]
    return X / np.linalg.norm(X, axis=1, keepdims=True)


X = np.hstack([unit(d) for d in D]).astype(np.float32)
np.savez(out, X=X, **{k: D[0][k] for k in keys})
print(out, X.shape)
