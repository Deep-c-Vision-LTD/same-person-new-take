#!/usr/bin/env python3
"""CREMA-D with about 50 labels per person: what is held out decides what is measured.

usage: python3 split_check.py <features.npz> <results of run.py, same seed> <out.json> [seed]

Every test image is scored with labels on the middle frames of four fifths of its person's
    frames      clips, tested clips included (a random split of frames)
    clips       clips, tested clips held out (many_clips of run.py)
    sentences   sentences, tested sentences held out with all of their clips
The clips of a person form a balanced table, sentence by expression. Holding out whole clips
removes examples of the tested expression only, which alone costs about 4 points, and the
examples that share the sentence of a test image all show other expressions. With `sentences`
every expression loses the same number of examples, so the letter reports `frames` against
`sentences`. This check was added after the results of run.py for seed 0 had been seen.
"""
import json
import os
import sys

from run import COARSE, PARTS, Logistic, feature_maps, folds_by_person, load, logits, many_labels, rows, shift_hits
import numpy as np
from joblib import Parallel, delayed


def many_sentences(o, q, seed):
    out, pos = {}, np.full(len(o.X), -1)
    pos[q] = np.arange(len(q))
    for p in np.unique(o.P[q]):
        c = np.where(o.full[p])[0]
        part = np.empty(len(c), int)
        part[np.random.default_rng([seed, p]).permutation(len(c))] = np.arange(len(c)) % PARTS
        for j in range(PARTS):
            at = pos[np.concatenate([o.IDX[p, :, s, v] for s in c[part == j] for v in o.ends])]
            R = np.concatenate([o.IDX[p, :, s, o.mid] for s in c[part != j]])
            assert (at >= 0).all() and (R >= 0).all()
            out.setdefault(len(R), []).append((at, np.tile(R, (len(at), 1))))
    return [tuple(map(np.concatenate, zip(*g))) for g in out.values()]


def fold(o, te, rs, seed, strength):
    tr = np.setdiff1d(np.arange(o.N), te)
    parts = np.array_split(np.random.default_rng(rs).permutation(tr), 5)          # as in run.py
    sets = lambda q: dict(frames=many_labels(o, q, False, seed), clips=many_labels(o, q, True, seed), sentences=many_sentences(o, q, seed))

    def score(fit_on, people, lams):
        i, a, q = rows(o, fit_on, o.all), rows(o, people, o.all), rows(o, people, o.ends)
        z, loc = np.full((len(o.X), o.K), np.nan), np.full(len(o.X), -1)
        z[a], loc[a] = logits(Logistic(o.X[i], o.E[i])(strength), o.X[a]), np.arange(len(a))
        G = feature_maps(o, i, a)
        return q, z, {(m, c): shift_hits(o, q, g, G[m], loc, z, lams(m, c)) for m in ('head', 'comp') for c, g in sets(q).items()}
    val = [score(np.setdiff1d(tr, h), h, lambda m, c: COARSE)[2] for h in parts[:2]]
    best = {k: max(COARSE, key=lambda l: (np.mean([v[k][l].mean() for v in val]), l)) for k in val[0]}
    q, z, H = score(tr, te, lambda m, c: (best[m, c],))
    R = {f'{m}|{c}': h[best[m, c]] for (m, c), h in H.items()}
    R['population'] = (z[q].argmax(1) == o.E[q]).astype(float)
    return dict(p=o.P[q], R=R, info={f'{m}|{c}': l for (m, c), l in best.items()}, labels={c: sorted({int(S.shape[1]) for _, S in g}) for c, g in sets(q).items()})


def main(path, ref, out, seed=0, jobs=10):
    o, S = load('cremad', path), json.load(open(ref))
    assert (S['dataset'], S['seed'], S['features']) == ('cremad', seed, os.path.basename(path))
    res = Parallel(n_jobs=jobs)(delayed(fold)(o, te, 1000 * seed + k, seed, S['chosen'][k]['strength']) for k, te in enumerate(folds_by_person(o.group, seed)))
    who = np.concatenate([r['p'] for r in res])
    per = {k: [round(float(v[who == p].mean() * 100), 5) for p in np.unique(who)]
           for k, v in ((k, np.concatenate([r['R'][k] for r in res])) for k in res[0]['R'])}
    assert np.allclose(per['population'], S['per_person']['population'], atol=1e-3)
    json.dump(dict(dataset='cremad', features=os.path.basename(path), seed=seed, people=len(np.unique(who)), n_test=len(who),
                   chosen=[r['info'] for r in res], labels=[r['labels'] for r in res], per_person=per), open(out, 'w'), indent=1)
    g = {k: np.mean(v) - np.mean(per['population']) for k, v in per.items() if k != 'population'}
    old = {c: np.mean(S['per_person'][f'head|many_{c}']) - np.mean(per['population']) for c in ('frames', 'clips')}
    print(os.path.basename(path), 'seed', seed, 'gain', {k: round(float(v), 1) for k, v in g.items()}, '| run.py head', {k: round(float(v), 1) for k, v in old.items()})


if __name__ == '__main__':
    main(*sys.argv[1:4], int(sys.argv[4]) if len(sys.argv) > 4 else 0, int(os.environ.get('NJ', 10)))
