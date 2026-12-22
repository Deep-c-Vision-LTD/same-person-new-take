#!/usr/bin/env python3
"""Do the two fixed settings of the learned penalty matter? (30 directions, 10% shrinkage)

usage: python3 settings_check.py <kdef|cremad> <features.npz> <results of run.py, same seed> <out.json> [seed]

The method of the letter (`center_comp` of center.py) is run again with one setting changed at a
time. Folds, classifier, example sets, tuning of lam and test images are those of center.py, so
the setting '30|0.1' must give its numbers. 'chosen' picks the number of directions, the shrinkage
and lam together on the training people of every fold, so that no test person has a say in them.
"""
import json
import os
import sys

from center import LAM, KINDS, Logistic, example_sets, folds_by_person, hits, load, moved, rows, wrong_people
import numpy as np
from adapt import scatter
from joblib import Parallel, delayed
from scipy.linalg import eigh

SETTINGS = [(r, .1) for r in (5, 10, 20, 30, 50, 100)] + [(30, s) for s in (.01, .03, .3, .6)]


def fits(o, F, i, strength, init=None):
    """center.fit, with one feature map for every setting"""
    m = Logistic(F[i], o.E[i])
    if init is not None:
        m.m.coef_, m.m.intercept_, m.m.classes_ = (np.array(v) for v in init)
    f, d, T = m(strength), F.shape[1], {}
    Sb, Sw = scatter(F, o.P, o.E, o.S, i, 'all')
    for s in sorted({s for _, s in SETTINGS}):
        top = max(r for r, t in SETTINGS if t == s)
        w, V = eigh(Sb, (1 - s) * Sw + s * np.trace(Sw) / d * np.eye(d), subset_by_index=[d - top, d - 1])
        for r in (r for r, t in SETTINGS if t == s):
            A = V[:, -r:] * np.sqrt(np.maximum(w[-r:], 0))
            T[r, s] = A / np.sqrt((((F[i] - m.mu) @ A) ** 2).sum(1).mean())
    return dict(f=f, mu=m.mu, sd=m.sd * np.sqrt(d), init=(m.m.coef_, m.m.intercept_, m.m.classes_)), T


def fold(o, te, rs, seed, strength):
    rng, tr = np.random.default_rng(rs), np.setdiff1d(np.arange(o.N), te)
    parts = np.array_split(rng.permutation(tr), 5)                            # as in run.py
    wrong_people(o, te, rng)
    q, R, info, start = rows(o, te, o.ends), {}, {}, {}
    inner = [rows(o, np.setdiff1d(tr, h), o.all) for h in parts]
    for c in ('same', 'separate'):
        kind, k = KINDS[c]
        F, s, val = moved(o, kind, k), strength['strength_centre_' + c], {}
        for n in range(5):
            B, T = fits(o, F, inner[n], s, start.get(n))
            start.setdefault(n, B['init'])
            b = rows(o, parts[n], o.ends)
            sets = example_sets(o, b, kind, k, first=True)
            for a in SETTINGS:
                for (name, l), v in hits(o, b, sets, {**B, 'T': T[a]}, {'center_comp': LAM}).items():
                    if name == 'center_comp':
                        val.setdefault((a, l), []).append(v.mean())
        B, T = fits(o, F, rows(o, tr, o.all), s, start.get('all'))
        start.setdefault('all', B['init'])
        val = {k_: np.mean(v) for k_, v in val.items()}
        sets = example_sets(o, q, kind, k)
        for a in SETTINGS:
            l = max(LAM, key=lambda l: (val[a, l], l))
            h = hits(o, q, sets, {**B, 'T': T[a]}, {'center_comp': (l,)})
            R[f'{a[0]}|{a[1]}|{c}'], info[f'{a[0]}|{a[1]}|{c}'] = h['center_comp', l], l
        a, l = max(val, key=lambda k_: (val[k_], k_[1]))                      # everything chosen on training people
        R[f'chosen|{c}'] = hits(o, q, sets, {**B, 'T': T[a]}, {'center_comp': (l,)})['center_comp', l]
        info[f'chosen|{c}'] = [*a, l]
    return dict(p=o.P[q], R=R, info=info)


def main(ds, path, ref, out, seed=0, jobs=10, only=None):
    o, S = load(ds, path), json.load(open(ref))
    assert (S['dataset'], S['seed'], S['features']) == (ds, seed, os.path.basename(path))
    F = list(enumerate(folds_by_person(o.group, seed)))
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, 1000 * seed + k, seed, S['chosen'][k]) for k, te in (F if only is None else F[:only]))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    json.dump(dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who),
                   chosen=[r['info'] for r in res], per_person=per), open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:5], int(sys.argv[5]) if len(sys.argv) > 5 else 0, int(os.environ.get('NJ', 10)),
         int(os.environ['ONLY']) if 'ONLY' in os.environ else None)
