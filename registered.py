#!/usr/bin/env python3
"""Predictions 1 to 9 judged on the output of the registered scripts, first division only.

usage: python3 registered.py <results/registered_sealed>
05_cremad.py, 08_adapt.py and 11_split.py were hashed before any CREMA-D accuracy existed and
run once. run.py replaced them before their output was opened (PLAN_CREMAD.md, amendment 3).
A prediction holds (+) if the 95% bootstrap interval over actors lies above zero.
"""
import json
import os
import sys

import numpy as np

ENC = ['ferv', 'dino', 'clip', 'siglip']
load = lambda stem: {e: {k: np.array(v) for k, v in json.load(open(os.path.join(sys.argv[1], f'{stem}_{e}_s0.json')))['per_person'].items()} for e in ENC}
F, A, S = load('cremad'), load('adapt_cremad'), load('split_cremad')
P = [('1 same > separate, raw fusion', F, 'fused_raw|same', 'fused_raw|separate'), ('1 same > separate, compensated fusion', F, 'fused_take|same', 'fused_take|separate'),
     ('2 compensated > raw fusion', F, 'fused_take|separate', 'fused_raw|separate'), ('3 compensated > same without examples', F, 'fused_take|separate', 'population_plus')]
P += [(f'4 {k} takes > {k} frames, fusion', F, f'budget_takes_{k}', f'budget_frames_{k}') for k in (2, 3)]
P += [(f'5 same > separate, {m}', A, f'{m}|same', f'{m}|separate') for m in ('head', 'comp')]
P += [('6 comp > head', A, 'comp|separate', 'head|separate'), ('7 comp > comp_none', A, 'comp|separate', 'comp_none|separate')]
P += [(f'8 {k} takes > {k} frames, {m}', A, f'{m}|takes_{k}', f'{m}|frames_{k}') for m in ('head', 'comp') for k in (2, 3)]
P += [(f'9 random frames > whole clips, {m}', S, f'{m}|frames', f'{m}|clips') for m in ('head', 'comp')]
n = len(next(iter(F['ferv'].values())))
i = np.random.default_rng(12345).integers(0, n, (10000, n))
for name, D, a, b in P:
    s = []
    for e in ENC:
        v = D[e][a] - D[e][b]
        lo, hi = np.percentile(v[i].mean(1), [2.5, 97.5])
        s.append(f"{e} {'+' if lo > 0 else '-'} {v.mean():+5.1f} [{lo:+.1f},{hi:+.1f}]")
    print(f'  {name:38s}', '  '.join(s))
