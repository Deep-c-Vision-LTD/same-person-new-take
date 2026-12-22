#!/usr/bin/env python3
"""Every number of the letter, from the per-person results of run.py, extra.py and center.py.

usage: python3 tables.py <results/final> <summary.json> [kdef|cremad|gray ...]
       the output of extra.py and center.py is read from <results/final>_extra and _center,
       that of repeat.py, split_check.py, budget.py, sentence_check.py and unsorted.py from the
       folders repeat, split, budget, sentence and unsorted beside <results/final>, that of settings_check.py,
       parts_check.py and mix_check.py from settings, parts and mix; gray is KDEF on gray face
       crops, read from <results/final>_gray and <results/final>_gray_center. The joined
       features of the four encoders (joined.py) are read from <results/final>_all and
       <results/final>_all_center, whole-network fine-tuning (finetune.py) from finetune

Accuracies are averaged over the divisions into folds first, person by person. Intervals are
95% percentile bootstrap intervals over people (10,000 resamples, unrounded). `mean` is the
average over the four encoders, with people resampled jointly. The last block tests the
predictions 1, 2 and 5 to 14 of PLAN_CREMAD.md on CREMA-D: a prediction holds only if the
interval lies entirely above zero. Predictions 3 and 4 are tested by registered.py, the numbers
for 15 are in the block on fine-tuning all weights.

The script stops if an encoder or a division is missing; PARTIAL=1 in the environment allows it.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

src, out = sys.argv[1], sys.argv[2]
SETS = sys.argv[3:] or ['kdef', 'cremad', 'gray']
ENC = ['ferv', 'dino', 'clip', 'siglip']
SHOWN = ('raw', 'head', 'centre', 'center_comp')     # columns of the letter's table
METHODS = ('raw', 'proj', 'centre', 'head', 'comp', 'comp_within', 'comp_none')


class Boot:
    def __init__(self, n):
        self.i = np.random.default_rng(12345).integers(0, n, (10000, n))

    def ci(self, v):
        b = v[self.i].mean(1)
        return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    def share(self, a, b):
        r = 100 * a[self.i].mean(1) / b[self.i].mean(1)
        return [float(100 * a.mean() / b.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def load(ds, e, base=None):
    base = base or src.rstrip('/') + ('_gray' if ds == 'gray' else '')
    ds = 'kdef' if ds == 'gray' else ds
    J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(base, f'{ds}_{e}_s*.json')))]
    if not J:
        return None, None
    assert len({(j['people'], j['n_test'], j['complete_series']) for j in J}) == 1 and len({j['seed'] for j in J}) == len(J)
    meta = dict(people=J[0]['people'], n_test=J[0]['n_test'], complete_series=J[0]['complete_series'], divisions=len(J))
    if 'labels' in J[0]['chosen'][0]:
        x = sorted({l for j in J for c in j['chosen'] for l in c['labels']})
        meta['labels'] = [x[0], x[-1]]
    M = {k: np.mean([j['per_person'][k] for j in J], 0) for k in J[0]['per_person']}
    for part in ('extra', 'center'):
        X = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(f'{base}_{part}', f'{ds}_{e}_s*.json')))]
        if [x['seed'] for x in X] == [j['seed'] for j in J]:
            assert all((x['people'], x['n_test']) == (meta['people'], meta['n_test']) for x in X)
            N = {k: np.mean([x['per_person'][k] for x in X], 0) for k in X[0]['per_person']}
            assert np.allclose(N.get('population', M['population']), M['population'], atol=1e-3), 'different population classifiers'
            if part == 'center':                  # the same classifier as centre in run.py, up to the solver's tolerance
                d = max(abs(N[f'center|{c}'].mean() - M[f'centre|{c}'].mean()) for c in ('same', 'separate'))
                assert d < 0.25, d
            M.update({k: v for k, v in N.items() if k not in ('population', 'center|same', 'center|separate', 'center|other')})
        elif X:
            print(f'note: {part}.py results of {ds} {e} left out, {len(X)} of {len(J)} divisions are there')
    return M, meta


def block(g, B):
    """g: gain over the population classifier, person by person"""
    r = {}
    for m in METHODS:
        s, t = g[f'{m}|same'], g[f'{m}|separate']
        r[m] = dict(same=B.ci(s), separate=B.ci(t), drop=B.ci(s - t), share=B.share(t, s), other=B.ci(g[f'{m}|other']))
        if f'{m}|other_trusted' in g:
            r[m]['other_trusted'] = B.ci(g[f'{m}|other_trusted'])
        if m != 'comp':
            r['comp_over_' + m] = B.ci(g['comp|separate'] - t)
    for m in ('neutral', 'lda', 'center_head', 'center_comp'):
        if f'{m}|same' in g:
            s, t = g[f'{m}|same'], g[f'{m}|separate']
            r[m] = dict(same=B.ci(s), separate=B.ci(t), drop=B.ci(s - t), share=B.share(t, s))
            r['comp_over_' + m] = B.ci(g['comp|separate'] - t)
    if 'center_comp|same' in g:
        for m in ('raw', 'centre', 'head', 'comp', 'center_head', 'lda', 'neutral'):
            if f'{m}|separate' in g:
                r['ours_over_' + m] = dict(same=B.ci(g['center_comp|same'] - g[f'{m}|same']), separate=B.ci(g['center_comp|separate'] - g[f'{m}|separate']))
        r['center_comp']['other'] = B.ci(g['center_comp|other'])
    if 'comp|view' in g:                          # separate take, but the angle of the test image
        r['view'] = {m: dict(gain=B.ci(g[f'{m}|view']), minus_same=B.ci(g[f'{m}|view'] - g[f'{m}|same']),
                             minus_separate=B.ci(g[f'{m}|view'] - g[f'{m}|separate'])) for m in ('head', 'comp')}
        r['view']['comp_over_head'] = B.ci(g['comp|view'] - g['head|view'])
    r['proj_over_raw'] = B.ci(g['proj|separate'] - g['raw|separate'])
    r['centre_over_head'] = {c: B.ci(g[f'centre|{c}'] - g[f'head|{c}']) for c in ('same', 'separate')}
    r['labels_add'] = {}                          # what the labels add to centring
    for m in ('head', 'comp'):
        s, t = (g[f'{m}|{c}'] - g[f'centre|{c}'] for c in ('same', 'separate'))
        r['labels_add'][m] = dict(same=B.ci(s), separate=B.ci(t), drop=B.ci(s - t), share=B.share(t, s))
    # best separate-take gain in the table, and the methods a paired interval does not separate from it
    shown = [m for m in SHOWN if f'{m}|separate' in g]
    top = max(shown, key=lambda m: g[f'{m}|separate'].mean())
    r['best'] = {m: bool(m == top or B.ci(g[f'{top}|separate'] - g[f'{m}|separate'])[1] <= 0) for m in shown}
    r['drop_head_minus_centre'] = B.ci(g['head|same'] - g['head|separate'] - g['centre|same'] + g['centre|separate'])
    if 'head|takes_3' in g:
        for m in ('center', 'center_head', 'center_comp'):          # one take: the separate condition
            if f'{m}|takes_3' in g:
                g[f'{m}|takes_1'] = g[f'{m}|frames_1'] = g['centre|separate' if m == 'center' else f'{m}|separate']
        both = [m for m in ('head', 'comp', 'center', 'center_head', 'center_comp') if f'{m}|takes_3' in g]
        r['budget'] = {k: B.ci(g[k]) for k in g if '|frames_' in k or '|takes_' in k}
        r['labels_by_takes'] = {f'{m}_{k}': B.ci(g[f'{m}|takes_{k}'] - g[f'center|takes_{k}']) for m in both if m != 'center' and 'center' in both for k in (1, 2, 3, 5, 10)}
        r['takes_minus_frames'] = {f'{m}_{k}': B.ci(g[f'{m}|takes_{k}'] - g[f'{m}|frames_{k}']) for m in both for k in (2, 3)}
        r['more_frames'] = {m: B.ci(g[f'{m}|frames_3'] - g[f'{m}|frames_1']) for m in both}
        r['more_takes'] = {f'{m}_{k}': B.ci(g[f'{m}|takes_{k}'] - g[f'{m}|takes_1']) for m in both for k in (3, 10)}
        r['budget_comp_over_head'] = {k: B.ci(g[f'comp|{k}'] - g[f'head|{k}']) for k in ('takes_3', 'takes_5', 'takes_10')}
        r['many'] = {m: dict(frames=B.ci(g[f'{m}|many_frames']), clips=B.ci(g[f'{m}|many_clips']), drop=B.ci(g[f'{m}|many_frames'] - g[f'{m}|many_clips']),
                             share=B.share(g[f'{m}|many_clips'], g[f'{m}|many_frames'])) for m in both}
    return r


CURVE = (1, 2, 3, 5, 10)


def curve(g, B):
    """gain over the number of takes, one middle frame from each"""
    r = {}
    for m in ('head', 'comp', 'center', 'center_head', 'center_comp'):
        v = {1: g['centre|separate' if m == 'center' else f'{m}|separate'], 2: g[f'{m}|mid_2'], 3: g[f'{m}|mid_3'], 5: g[f'{m}|takes_5'], 10: g[f'{m}|takes_10']}
        r[m] = {str(k): B.ci(x) for k, x in v.items()}
        if m != 'center':
            r[m + '_labels'] = {str(k): B.ci(v[k] - g['centre|separate'] if k == 1 else v[k] - g[f'center|mid_{k}'] if k < 5 else v[k] - g[f'center|takes_{k}']) for k in CURVE}
    r['ours_over_head'] = {str(k): B.ci((g['center_comp|separate'] - g['head|separate']) if k == 1 else g[f"center_comp|{'mid' if k < 5 else 'takes'}_{k}"] - g[f"head|{'mid' if k < 5 else 'takes'}_{k}"]) for k in CURVE}
    r['ours_over_center_head'] = {str(k): B.ci((g['center_comp|separate'] - g['center_head|separate']) if k == 1 else g[f"center_comp|{'mid' if k < 5 else 'takes'}_{k}"] - g[f"center_head|{'mid' if k < 5 else 'takes'}_{k}"]) for k in CURVE}
    return r


def sentence(g, B):
    """what a new take costs when the sentence stays the same (acted at low or high intensity, and
    the mean of both) and when it does not"""
    r = {}
    for m in ('head', 'center', 'center_head', 'center_comp'):
        v = {k: g[f'{m}|{k}'] for k in ('same', 'low', 'high', 'sentence', 'other')}
        r[m] = dict(**{k: B.ci(x) for k, x in v.items()}, take=B.ci(v['same'] - v['sentence']), new_sentence=B.ci(v['same'] - v['other']), other_share=B.share(v['other'], v['same']),
                    take_low=B.ci(v['same'] - v['low']), take_high=B.ci(v['same'] - v['high']), low_minus_other=B.ci(v['low'] - v['other']))
    return r


def splits(g, B):
    r = {}
    for m in ('head', 'comp'):
        v = {c: g[f'{m}|split_{c}'] for c in ('frames', 'clips', 'sentences')}
        r[m] = dict(**{c: B.ci(x) for c, x in v.items()}, drop=B.ci(v['frames'] - v['sentences']), share=B.share(v['sentences'], v['frames']))
    return r


def unsorted(g, B):
    """centering on clips drawn at random, against centering on one example of every expression,
    fine-tuning and the proposed method (all with separate takes)"""
    return {k.split('|')[1]: dict(gain=B.ci(g[k]), **{'minus_' + m: B.ci(g[k] - g[f'{m}|separate']) for m in ('centre', 'head', 'center_comp')}) for k in g if k.startswith('unsorted|')}


def mix(g, B):
    """centering on six neutral clips for everybody, and on six random clips when those of the new
    person are neutral with probability 17 (as in training), 50, 70 or 90%"""
    return {k.split('|')[1]: dict(gain=B.ci(g[k]), minus_head=B.ci(g[k] - g['head|separate']), minus_random_6=B.ci(g[k] - g['unsorted|random_6']),
                                  minus_pool_17=B.ci(g[k] - g['mix|pool_17'])) for k in g if k.startswith('mix|')}


def beside(folder, ds, e, seeds):
    """results of repeat.py or split_check.py, if every division is there"""
    X = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(src.rstrip('/')), folder, f'{ds}_{e}_s*.json')))]
    if not X or [x['seed'] for x in X] != seeds:
        if X:
            print(f'note: {folder} results of {ds} {e} left out, {len(X)} of {len(seeds)} divisions are there')
        return None
    return {k: np.mean([x['per_person'][k] for x in X], 0) for k in X[0]['per_person']}


def repeats(T, B):
    """how much of a person's logits repeats: correlation of an example view with a test view
    of the same take and of another take, and the share of the covariance that is carried over"""
    r = {}
    for part in ('own', 'mean'):
        ok = lambda w, c: T[f'{part}_{c}'][w].sum(-1) / np.sqrt(T[f'{part}_ex'][w].sum(-1) * T[f'{part}_te'][w].sum(-1))
        carried = lambda w: T[f'{part}_sep'][w].sum(-1) / T[f'{part}_same'][w].sum(-1)
        for name, f in (('same', lambda w: ok(w, 'same')), ('separate', lambda w: ok(w, 'sep')), ('carried', lambda w: 100 * carried(w))):
            r[f'{part}_{name}'] = [float(f(np.arange(len(T[f'{part}_ex'])))), *map(float, np.percentile(f(B.i), [2.5, 97.5]))]
    return r


def explains(T, g, B):
    """person by person: does the loss of a method (gain with the same minus gain with a new take) follow what
    the person's residual ('own') and mean lose from one take to another? Partial rank correlations over
    people, each part given the other. What a part loses is an amount of covariance; the keys with
    '_share' take the share that every person loses instead. T: sums of repeat.py for every backbone; g: mean gains"""
    lost = {k: np.mean([(t[f'{k}_same'] - t[f'{k}_sep']) / t[f'{k}_same'].sum() for t in T], 0) for k in ('own', 'mean')}
    kept = {k: [np.mean([t[f'{k}_{c}'] / t[f'{k}_same'].sum() for t in T], 0) for c in ('sep', 'same')] for k in lost}
    assert min(v[1].min() for v in kept.values()) > 0
    w = np.vstack([np.arange(len(lost['own'])), B.i])                  # first row: everybody once

    def ranks(v):
        r = rankdata(v[w], axis=1)
        r -= r.mean(1, keepdims=True)
        return r / np.sqrt((r ** 2).sum(1, keepdims=True))
    dot = lambda a, b: (a * b).sum(1)
    r = {}
    for end, L in (('', lost), ('_share', {k: 1 - v[0] / v[1] for k, v in kept.items()})):
        own, mean = ranks(L['own']), ranks(L['mean'])
        for m in ('head', 'centre'):
            loss, z = ranks(g[f'{m}|same'] - g[f'{m}|separate']), dot(own, mean)
            for k, a, b in (('residual', own, mean), ('mean', mean, own)):
                x, y = dot(loss, a), dot(loss, b)
                v = (x - y * z) / np.sqrt((1 - y ** 2) * (1 - z ** 2))
                r.setdefault(m, {})[k + end] = [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]
    return r


def settings(p, lam_ours, B):
    """our method with other numbers of directions and other shrinkage, new take; 'chosen' takes both
    from the training people. p: {'directions|shrinkage|condition': gains}, lam_ours: the gains of the letter's setting"""
    r = {k[:-9]: dict(gain=B.ci(v), minus_letter=B.ci(v - lam_ours)) for k, v in p.items() if k.endswith('|separate')}
    other = [v['gain'][0] for k, v in r.items() if k != 'chosen']
    return dict(range=[min(other), max(other)], **r)


def parts(ds, g, B):
    """retention by tested sentence, mean of backbones and divisions, with an interval over people and
    sentences; and fine-tuning with a new take when its penalty was tuned for the same take"""
    J = [[json.load(open(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(src.rstrip('/')), 'parts', f'{ds}_{e}_s*.json')))] for e in ENC]
    if not all(J):
        return None
    A = lambda by, k: np.array([[np.array(j[by][k], float) for j in x] for x in J]).mean((0, 1))
    q, r = A('by_series', 'population'), {}
    rng = np.random.default_rng(12345)
    P, T = ([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(10000)] for n in q.shape)
    for m, mine in (('head', 'head'), ('center', 'centre'), ('center_comp', 'center_comp')):
        s, t = (A('by_series', f'{m}|{c}') - q for c in ('same', 'separate'))
        both = [np.einsum('bp,pt,bt->b', np.array(P, float), np.nan_to_num(x), np.array(T, float)) for x in (t, s)]
        kept = 100 * np.nanmean(t, 0) / np.nanmean(s, 0)
        r[m] = dict(by_sentence=[float(x) for x in kept], range=[float(kept.min()), float(kept.max())],
                    people_and_sentences=[float(100 * np.nansum(t) / np.nansum(s)), *map(float, np.percentile(100 * both[0] / both[1], [2.5, 97.5]))])
        for c in ('same', 'separate'):                    # nothing new was tuned, so the main results must come back
            assert abs((A('per_person', f'{m}|{c}') - A('per_person', 'population')).mean() - g[f'{mine}|{c}'].mean()) < 0.05, (ds, m, c)
    names = J[0][0]['expressions']                       # what our method adds to centering: neutral images, the emotions, every expression
    n = names.index('NEU' if ds == 'cremad' else 'NE')
    for c in ('same', 'separate'):
        d = A('by_expression', f'center_comp|{c}') - A('by_expression', f'center|{c}')
        r.setdefault('ours_over_centre', {})[c] = dict(neutral=B.ci(d[:, n]), emotions=B.ci(np.delete(d, n, 1).mean(1)), **{x: B.ci(d[:, k]) for k, x in enumerate(names)})
    w = A('per_person', 'head|separate_tuned_same') - A('per_person', 'population')
    r['head']['tuned_same'] = dict(gain=B.ci(w), share=B.share(w, g['head|same']), cost=B.ci(w - g['head|separate']))
    return r


OUT = {}
for ds in SETS:
    D, G, SENT, SET, REP = {}, [], [], [], []
    for e in ENC:
        M, meta = load(ds, e)
        if M is None:
            continue
        B, p = Boot(meta['people']), M['population']
        g = {k: v - p for k, v in M.items() if k != 'population' and 'revealed' not in k}
        D[e] = dict(population=B.ci(p), revealed={m: B.ci(M[f'take_revealed|{m}']) for m in ('raw', 'proj')}, **block(g, B))
        D.setdefault('meta', meta)
        seeds = [json.load(open(f))['seed'] for f in sorted(glob.glob(os.path.join(src, f'{ds}_{e}_s*.json')))]          # none for gray
        T = beside('repeat', ds, e, seeds)
        if T is not None:
            D[e]['repeat'] = repeats(T, B)
            REP.append(T)
        S = beside('split', ds, e, seeds) if ds == 'cremad' else None
        if S is not None:
            assert np.allclose(S['population'], p, atol=1e-3)
            g.update({f"{k.split('|')[0]}|split_{k.split('|')[1]}": v - p for k, v in S.items() if k != 'population'})
            D[e]['split'] = splits(g, B)
        S = beside('budget', ds, e, seeds) if ds == 'cremad' else None
        if S is not None and 'center_comp|takes_5' in g:
            assert np.allclose(S['population'], p, atol=1e-3)
            g.update({k: v - p for k, v in S.items() if k != 'population'})
            D[e]['curve'] = curve(g, B)
        S = beside('sentence', ds, e, seeds) if ds == 'cremad' else None
        if S is not None:
            SENT.append({k: v - S['population'] for k, v in S.items() if k != 'population'})
            b = Boot(len(S['population']))       # only the actors who have every clip of this sentence
            D[e]['sentence'] = dict(people=len(b.i[0]), population=b.ci(S['population']), **sentence(SENT[-1], b))
        S = beside('unsorted', ds, e, seeds) if ds == 'cremad' else None
        if S is not None:
            g.update({f'unsorted|{k}': v - p for k, v in S.items()})
            D[e]['unsorted'] = unsorted(g, B)
        X = beside('mix', ds, e, seeds) if ds == 'cremad' and S is not None else None
        if X is not None:
            g.update({f'mix|{k}': v - p for k, v in X.items()})
            D[e]['mix'] = mix(g, B)
        S = beside('settings', ds, e, seeds) if ds == 'kdef' else None
        if S is not None:
            assert np.allclose(S['30|0.1|separate'], M['center_comp|separate'], atol=1e-3)
            SET.append({k: v - p for k, v in S.items()})
        assert D['meta'] == meta, (ds, e, meta)
        G.append(g)
    if D:
        G = [{k: g[k] for k in G[0] if all(k in x for x in G)} for g in G]          # what every encoder has
        D['mean'] = dict(encoders=len(G), **block({k: np.mean([g[k] for g in G], 0) for k in G[0]}, Boot(D['meta']['people'])))
        r = [D[e]['revealed']['raw'][0] for e in ENC if e in D]
        D['revealed_range'] = [min(r), max(r)]
        if all('repeat' in D[e] for e in ENC if e in D):
            D['repeat_range'] = {k: [f(D[e]['repeat'][k][0] for e in ENC if e in D) for f in (min, max)] for k in D[ENC[0]]['repeat']}
            D['repeat_range']['own_take_only'] = [100 - x for x in D['repeat_range']['own_carried'][::-1]]
        if all('curve' in D[e] for e in ENC if e in D):
            D['mean']['curve'] = curve({k: np.mean([x[k] for x in G], 0) for k in G[0]}, Boot(D['meta']['people']))
        if SENT and len(SENT) == len(G):
            n = D[ENC[0]]['sentence']['people']
            D['mean']['sentence'] = dict(people=n, **sentence({k: np.mean([x[k] for x in SENT], 0) for k in SENT[0]}, Boot(n)))
        if all('head|split_frames' in x for x in G):
            D['mean']['split'] = splits({k: np.mean([x[k] for x in G], 0) for k in G[0]}, Boot(D['meta']['people']))
        if all('unsorted' in D[e] for e in ENC if e in D):
            D['mean']['unsorted'] = unsorted({k: np.mean([x[k] for x in G], 0) for k in G[0]}, Boot(D['meta']['people']))
        if all('mix' in D[e] for e in ENC if e in D):
            D['mean']['mix'] = mix({k: np.mean([x[k] for x in G], 0) for k in G[0]}, Boot(D['meta']['people']))
        if ds != 'gray':                            # learned minus isotropic penalty, with and without centering
            g = {k: np.mean([x[k] for x in G], 0) for k in G[0]}
            if len(REP) == len(G):
                D['mean']['explains'] = explains(REP, g, Boot(D['meta']['people']))
            i, kept = Boot(D['meta']['people']).i, lambda m, w: 100 * g[f'{m}|separate'][w].mean(-1) / g[f'{m}|same'][w].mean(-1)
            D['mean']['ours_share_minus_head'] = [float(kept('center_comp', np.arange(i.shape[1])) - kept('head', np.arange(i.shape[1]))),
                                                  *map(float, np.percentile(kept('center_comp', i) - kept('head', i), [2.5, 97.5]))]
            D['mean']['penalty_adds'] = {c: {n: Boot(D['meta']['people']).ci(g[f'{a}|{c}'] - g[f'{b}|{c}']) for n, a, b in (('plain', 'comp', 'head'), ('centered', 'center_comp', 'center_head'))} for c in ('same', 'separate')}
        if SET and len(SET) == len(G):
            D['mean']['settings'] = settings({k: np.mean([x[k] for x in SET], 0) for k in SET[0]}, np.mean([x['center_comp|separate'] for x in G], 0), Boot(D['meta']['people']))
        X = parts(ds, {k: np.mean([x[k] for x in G], 0) for k in G[0]}, Boot(D['meta']['people'])) if ds != 'gray' and len(G) == len(ENC) else None
        if X:
            D['mean']['parts'] = X
        D['population_range'] = [f(D[e]['population'][0] for e in ENC if e in D) for f in (min, max)]
        OUT[ds] = D
for ds in [d for d in SETS if d != 'gray']:
    M, meta = load(ds, 'all', src.rstrip('/') + '_all')          # the four encoders side by side
    if M is not None:
        g = {k: v - M['population'] for k, v in M.items() if k != 'population' and 'revealed' not in k}
        OUT.setdefault('all', {})[ds] = dict(meta=meta, population=Boot(meta['people']).ci(M['population']), **block(g, Boot(meta['people'])))
    for e in ENC:                                                # all weights of the network
        J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(src.rstrip('/')), 'finetune', f'{ds}_{e}_s*.json')))]
        if not J:
            continue
        P = {k: np.mean([j['per_person'][k] for j in J], 0) for k in J[0]['per_person']}
        B, g = Boot(J[0]['people']), {k: v - P['population'] for k, v in P.items()}
        r = {m: dict(same=B.ci(g[f'{m}|same']), separate=B.ci(g[f'{m}|separate']), drop=B.ci(g[f'{m}|same'] - g[f'{m}|separate']),
                     share=B.share(g[f'{m}|separate'], g[f'{m}|same'])) for m in ('full', 'center_full', 'head')}
        r.update(population=B.ci(P['population']), n_test=J[0]['n_test'], centre=dict(separate=B.ci(g['centre|separate']), same_images=B.ci(g['centre|same_images'])))
        for a, b in (('center_full', 'full'), ('center_full', 'centre'), ('full', 'centre'), ('head', 'centre')):
            r[f'{a}_over_{b}'] = B.ci(g[f'{a}|separate'] - g[f'{b}|separate'])
        r['full_over_head'] = {c: B.ci(g[f'full|{c}'] - g[f'head|{c}']) for c in ('same', 'separate')}
        OUT.setdefault('finetune', {}).setdefault(ds, {})[e] = r
R = [OUT[d]['repeat_range'] for d in OUT if 'repeat_range' in OUT[d]]
if R:
    OUT['repeat'] = dict(mean_carried_min=min(r['mean_carried'][0] for r in R), mean_carried_max=max(r['mean_carried'][1] for r in R))
R = [OUT[d]['mean']['penalty_adds'] for d in OUT if 'penalty_adds' in OUT[d].get('mean', {})]
if R:
    OUT['penalty_adds'] = {c: [f(v[0] for r in R for v in r[c].values()) for f in (min, max)] for c in ('same', 'separate')}
if not os.environ.get('PARTIAL'):
    for ds, D in [(d, OUT.get(d)) for d in SETS]:
        assert D and D['mean']['encoders'] == len(ENC) and D['meta']['divisions'] == 3, f'{ds}: results are incomplete'
        assert ds == 'gray' or all(w in D['mean'] for w in ('parts', 'explains') + ('settings',) * (ds == 'kdef')), f'{ds}: results are incomplete'
        want = {'kdef': ('repeat', 'view', 'center_comp', 'lda'), 'cremad': ('repeat', 'split', 'curve', 'sentence', 'unsorted', 'mix', 'center_comp', 'lda'), 'gray': ('center_comp',)}[ds]
        assert all(w in D[e] for w in want for e in ENC), f'{ds}: results are incomplete'
json.dump(OUT, open(out, 'w'), indent=1)

f = lambda v: f'{v[0]:+5.1f} [{v[1]:+.1f},{v[2]:+.1f}]'
h = lambda v: f'{v[0]:3.0f}% [{v[1]:.0f},{v[2]:.0f}]'
for ds, D in [(d, OUT[d]) for d in SETS if d in OUT]:
    print(f"\n#### {ds} {D['meta']}")
    for e in [x for x in ENC + ['mean'] if x in D]:
        r = D[e]
        print(f"{e:7s}", f"population {r['population'][0]:.1f}, own take is the more similar one {r['revealed']['raw'][0]:.0f}%" if e != 'mean' else '')
        for m in METHODS:
            print(f"     {m:12s} same {f(r[m]['same'])} separate {f(r[m]['separate'])} drop {f(r[m]['drop'])} survives {h(r[m]['share'])} wrong person {f(r[m]['other'])}" + (f" | comp minus this {f(r['comp_over_' + m])}" if m != 'comp' else ''))
        for m in ('neutral', 'lda', 'center_head', 'center_comp'):
            if m in r:
                print(f"     {m:12s} same {f(r[m]['same'])} separate {f(r[m]['separate'])} drop {f(r[m]['drop'])} | comp minus this {f(r['comp_over_' + m])}")
        if 'center_comp' in r:
            print('     centering + compensated prior minus', {m: f(r['ours_over_' + m]['separate']) for m in ('centre', 'head', 'comp', 'center_head')}, 'wrong person', f(r['center_comp']['other']), 'best', [m for m, v in r['best'].items() if v])
        if 'labels_by_takes' in r:
            print('     minus centering with the same takes', {k: f(v) for k, v in r['labels_by_takes'].items()})
        if 'repeat' in r:
            print('     repeats in another take:', {k: f"{v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]" for k, v in r['repeat'].items()})
        if 'split' in r:
            print('     four fifths labelled', {m: f"frames {f(v['frames'])} clips {f(v['clips'])} sentences {f(v['sentences'])} frames minus sentences {f(v['drop'])} survives {h(v['share'])}" for m, v in r['split'].items()})
        if 'curve' in r:
            print('     takes, middle frames', {m: {k: round(x[0], 1) for k, x in r['curve'][m].items()} for m in ('head', 'comp', 'center', 'center_head', 'center_comp')})
            print('     ours: labels add', {k: f(x) for k, x in r['curve']['center_comp_labels'].items()}, '| minus fine-tuning', {k: f(x) for k, x in r['curve']['ours_over_head'].items()})
        if 'sentence' in r:
            print('     same take / same sentence, low / high / other sentence', {m: f"{f(v['same'])} {f(v['low'])} {f(v['high'])} {f(v['other'])}, new take costs low {f(v['take_low'])} high {f(v['take_high'])} mean {f(v['take'])}, other sentence {f(v['new_sentence'])}" for m, v in r['sentence'].items() if m not in ('people', 'population')}, r['sentence']['people'], 'people')
        if 'view' in r:
            print('     separate take from the test angle:', {m: f"{f(r['view'][m]['gain'])} minus same {f(r['view'][m]['minus_same'])}" for m in ('head', 'comp')}, 'comp - head', f(r['view']['comp_over_head']))
        print('     labels add to centring:', {m: f"same {f(r['labels_add'][m]['same'])} separate {f(r['labels_add'][m]['separate'])} survives {h(r['labels_add'][m]['share'])}" for m in ('head', 'comp')})
        if 'unsorted' in r:
            print('     centering on unsorted clips', {k: f"{f(v['gain'])} minus fine-tuning {f(v['minus_head'])} minus centering on one of each {f(v['minus_centre'])}" for k, v in r['unsorted'].items()})
        if 'explains' in r:
            print('     person by person, loss of a method against what the residual and the mean lose:', {m: {k: '%+.2f [%+.2f, %+.2f]' % tuple(v) for k, v in x.items()} for m, x in r['explains'].items()})
            print('     retention of ours minus that of fine-tuning', f(r['ours_share_minus_head']))
        if 'mix' in r:
            print('     centering, six neutral clips for everybody, or neutral with that probability for the new person', {k: f"{f(v['gain'])} minus fine-tuning {f(v['minus_head'])}" for k, v in r['mix'].items()})
        if 'settings' in r:
            print('     other settings of the learned penalty, new take', {k: f"{f(v['gain'])} minus the letter's {f(v['minus_letter'])}" for k, v in r['settings'].items() if k != 'range'})
        if 'parts' in r:
            print('     retention by sentence or series', {m: f"{' '.join(f'{x:.0f}' for x in v['by_sentence'])} | over people and sentences {h(v['people_and_sentences'])}" for m, v in r['parts'].items() if m != 'ours_over_centre'},
                  '| ours minus centering, new take: neutral', f(r['parts']['ours_over_centre']['separate']['neutral']), 'emotions', f(r['parts']['ours_over_centre']['separate']['emotions']),
                  '| fine-tuning, new take, penalty tuned for the same take', f(r['parts']['head']['tuned_same']['gain']), 'survives', h(r['parts']['head']['tuned_same']['share']))
        if 'budget' in r:
            print('     budget', {k: round(v[0], 1) for k, v in r['budget'].items()})
            print('     takes minus frames', {k: f(v) for k, v in r['takes_minus_frames'].items()}, '| 3 frames minus 1', {k: f(v) for k, v in r['more_frames'].items()}, '| takes minus 1 take', {k: f(v) for k, v in r['more_takes'].items()})
            print('     80% of clips labelled', {m: f"random frames {f(v['frames'])} whole clips {f(v['clips'])} drop {f(v['drop'])} survives {h(v['share'])}" for m, v in r['many'].items()})

for ds, r in OUT.get('all', {}).items():
    print(f"\n#### four encoders side by side, {ds} {r['meta']}: population {r['population'][0]:.1f}")
    for m in ('raw', 'head', 'centre', 'comp', 'center_head', 'center_comp'):
        if m in r:
            print(f"     {m:12s} same {f(r[m]['same'])} separate {f(r[m]['separate'])} drop {f(r[m]['drop'])} survives {h(r[m]['share'])}")
    if 'center_comp' in r:
        print('     ours minus', {m: f(r['ours_over_' + m]['separate']) for m in ('centre', 'head', 'comp', 'center_head')}, 'best', [m for m, v in r['best'].items() if v])
for ds, e, r in [(ds, e, r) for ds, x in OUT.get('finetune', {}).items() for e, r in x.items()]:
    print(f"\n#### 15 all weights of {e}, {ds}: population {r['population'][0]:.1f}, centering, separate {f(r['centre']['separate'])}, {r['n_test']} test images")
    for m in ('full', 'center_full', 'head'):
        print(f"     {m:12s} same {f(r[m]['same'])} separate {f(r[m]['separate'])} drop {f(r[m]['drop'])} survives {h(r[m]['share'])}")
    print('     separate:', ' | '.join(f"{k.replace('_over_', ' minus ')} {f(r[k])}" for k in ('center_full_over_full', 'center_full_over_centre', 'full_over_centre', 'head_over_centre')), '| full minus head', {c: f(v) for c, v in r['full_over_head'].items()})

if 'cremad' in OUT:
    D = OUT['cremad']
    PRED = [('1 same > separate, raw fusion', lambda r: r['raw']['drop']), ('1 same > separate, projected fusion', lambda r: r['proj']['drop']),
            ('2 projected > raw fusion', lambda r: r['proj_over_raw']), ('5 same > separate, head', lambda r: r['head']['drop']), ('5 same > separate, comp', lambda r: r['comp']['drop']),
            ('6 comp > head', lambda r: r['comp_over_head']), ('7 comp > comp_none', lambda r: r['comp_over_comp_none'])]
    PRED += [(f'8 {k} takes > {k} frames, {m}', lambda r, m=m, k=k: r['takes_minus_frames'][f'{m}_{k}']) for m in ('head', 'comp') for k in (2, 3)]
    PRED += [(f'9 random frames > whole clips, {m}', lambda r, m=m: r['many'][m]['drop']) for m in ('head', 'comp')]
    PRED += [('10 head loses more than centring', lambda r: r['drop_head_minus_centre']), ('11 comp > centring', lambda r: r['comp_over_centre'])]
    if 'neutral' in D['mean']:
        PRED += [('12a comp > neutral subtraction', lambda r: r['comp_over_neutral']), ('12b comp > moved discriminant', lambda r: r['comp_over_lda'])]
    if 'center_comp' in D['mean']:
        PRED += [('13a centering + comp > centering', lambda r: r['ours_over_centre']['separate']), ('13b centering + comp > head', lambda r: r['ours_over_head']['separate'])]
    if 'sentence' in D['mean']:
        PRED += [('14a same take > other take, same words, head', lambda r: r['sentence']['head']['take']), ('14b the same, centering + comp', lambda r: r['sentence']['center_comp']['take'])]
    print('\n#### registered predictions on CREMA-D (+ holds, - fails)')
    for name, get in PRED:
        v = {e: get(D[e]) for e in ENC + ['mean'] if e in D}
        print(f"  {name:38s}", '  '.join(f"{e} {'+' if x[1] > 0 else '-'} {f(x)}" for e, x in v.items()))
