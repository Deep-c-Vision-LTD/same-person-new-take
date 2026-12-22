#!/usr/bin/env python3
"""Fine-tuning of the whole network for one person, instead of the classifier only.

usage: python3 -I finetune.py <kdef|cremad> <ferv|dino> <features.npz> <results of run.py, same seed> <images> <out.json> [seed]

images: the KDEF folder, or the folder of CREMA-D crops.
The network is the encoder followed by the population classifier of the fold, so it starts as
the population classifier of run.py. For every person and series, all weights are fine-tuned
with Adam on the one image per expression of that series. The result is tested on the test
images of this series (same take) and of the person's other series (separate take). KDEF: both
series. CREMA-D: two random sentences per actor. Learning rate and number of steps are
chosen on the people of the other folds, separately for each condition.

    full         all weights of the network
    center_full  the same after centering: the mean feature vector of the examples is
                 subtracted, and the population classifier was trained on centered features
    head         the classifier only, equation (2) as in run.py, on the same images
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.expanduser('~/Library/Python/3.9/lib/python/site-packages'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
from photos import SQUARE, files, photo
from run import Logistic, folds_by_person, load, logits, rows, solve_each
import numpy as np
import torch
import torchvision.transforms as T
from joblib import Parallel, delayed
from PIL import Image

LRS = tuple(float(v) for v in os.environ.get('LRS', '3e-6,1e-5,3e-5').split(','))
STEPS = (1, 2, 4, 8)
MODES = ('full', 'center_full')


def image_paths(o, ds, path, root):
    D = np.load(path)
    if ds == 'cremad':
        return [os.path.join(root, f'{a}_{s}_{e}_{v}_{f}.jpg') for a, s, e, v, f in zip(*(D[k] for k in ('actor', 'sentence', 'emotion', 'level', 'frame')))]
    path_of = files(root)
    names = [s + p + e + a for s, p, e, a in zip(*(D[k] for k in ('series', 'person', 'expr', 'angle')))]
    return [path_of[n] for n in names]


def encoder(which):
    if which == 'ferv':
        from transformers import AutoImageProcessor, ViTForImageClassification
        mid = 'trpakov/vit-face-expression'
        net = ViTForImageClassification.from_pretrained(mid).vit
        f = lambda x: net(pixel_values=x).last_hidden_state[:, 0]
    else:
        from transformers import AutoImageProcessor, Dinov2Model
        mid = 'facebook/dinov2-base'
        net = Dinov2Model.from_pretrained(mid)
        f = lambda x: net(pixel_values=x).pooler_output
    return AutoImageProcessor.from_pretrained(mid), net.float().eval().to('mps'), f


def main(ds, which, path, ref, root, out, seed=0, people=None):
    o, S = load(ds, path), json.load(open(ref))
    assert (S['dataset'], S['seed'], S['features']) == (ds, seed, os.path.basename(path))
    folds = folds_by_person(o.group, seed)
    fold_of = np.empty(o.N, int)
    for k, te in enumerate(folds):
        fold_of[te] = k
    people = range(o.N) if people is None else people
    series = {p: np.sort(np.random.default_rng([seed, p]).permutation(np.where(o.full[p])[0])[:2]) for p in people}

    # population classifiers of the folds, on plain and on centered features, in standardised form
    first = np.where(o.full[o.P, o.S], o.first[o.P, o.S], 0)
    Fs = {'full': (o.X, 'strength'), 'center_full': (o.X - o.M[o.P, first], 'strength_centre_separate')}

    def classifier(k, mode):
        F, s = Fs[mode]
        i = rows(o, np.setdiff1d(np.arange(o.N), folds[k]), o.all)
        m = Logistic(F[i], o.E[i])
        W, b = m(S['chosen'][k][s])
        return dict(W=W, b=b, A=W * m.sd, c=b + W @ m.mu, mu=m.mu, sd=m.sd)
    need = sorted({int(fold_of[p]) for p in people})
    C = dict(zip([(k, m) for k in need for m in MODES], Parallel(n_jobs=4, prefer='threads')(delayed(classifier)(k, m) for k in need for m in MODES)))
    print('classifiers ready', flush=True)

    # images
    ip, net, f = encoder(which)
    paths = image_paths(o, ds, path, root)
    ex = {(p, s): o.IDX[p, :, s, o.mid] for p in people for s in series[p]}
    te = {(p, s): np.array([r for v in o.ends for r in o.IDX[p, :, s, v] if r >= 0]) for p in people for s in series[p]}
    use = np.unique(np.concatenate(list(ex.values()) + list(te.values())))
    size = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC, antialias=True)

    def picture(r):
        im = photo(paths[r]).crop(SQUARE['wide']) if ds == 'kdef' else Image.open(paths[r]).convert('RGB')
        return np.asarray(size(im))
    pics = torch.from_numpy(np.stack(Parallel(n_jobs=4, prefer='threads')(delayed(picture)(r) for r in use)))
    at = {r: i for i, r in enumerate(use)}
    mean, std = (torch.tensor(v, device='mps').view(1, 3, 1, 1) for v in (ip.image_mean, ip.image_std))
    batch = lambda R: (pics[[at[r] for r in R]].to('mps').permute(0, 3, 1, 2).float() / 255 - mean) / std
    unit = lambda h: h / h.norm(dim=1, keepdim=True)
    with torch.no_grad():                                                     # same features as in the file?
        r = use[:: max(1, len(use) // 24)][:24]
        gap = 1 - (unit(f(batch(r))).cpu().numpy() * o.X[r]).sum(1)
        print(f'images ready: {len(use)}; largest cosine distance to the stored features {gap.max():.1e}', flush=True)
        assert gap.max() < 1e-3

    # adaptation
    body = list(net.parameters())
    base = [w.detach().clone() for w in body]
    tens = lambda a: torch.tensor(a, dtype=torch.float32, device='mps')
    hit, t0 = {}, time.time()
    for n, p in enumerate(people):
        tests = np.concatenate([te[p, s] for s in series[p]])
        home, yt, xt = o.S[tests], o.E[tests], batch(tests)
        for mode in MODES:
            c = C[int(fold_of[p]), mode]
            mu, sd = tens(c['mu']), tens(c['sd'])
            for s in series[p]:
                xe, ye = batch(ex[p, s]), torch.tensor(o.E[ex[p, s]], device='mps')

                def scores(with_tests):
                    h = unit(f(xe))
                    m = h.mean(0) if mode == 'center_full' else 0
                    g = unit(f(xt)) if with_tests else h
                    return ((g - m - mu) / sd) @ A.T + b
                for lr in LRS:
                    with torch.no_grad():
                        torch._foreach_copy_(body, base)
                    A, b = tens(c['A']).requires_grad_(), tens(c['c']).requires_grad_()
                    opt = torch.optim.Adam([*body, A, b], lr=lr, fused=True)
                    for step in range(STEPS[-1] + 1):
                        if step in STEPS or (step == 0 and lr == LRS[0]):
                            with torch.no_grad():
                                ok = scores(True).argmax(1).cpu().numpy() == yt
                            key = (mode, lr, step) if step else (mode, 0, 0)
                            hit.setdefault((*key, 'same'), {}).setdefault(p, []).append(ok[home == s])
                            hit.setdefault((*key, 'separate'), {}).setdefault(p, []).append(ok[home != s])
                        if step < STEPS[-1]:
                            opt.zero_grad(set_to_none=True)
                            torch.nn.functional.cross_entropy(scores(False), ye).backward()
                            opt.step()
        if n in (0, 4) or n % 10 == 9:
            print(f'{n + 1} people, {time.time() - t0:.0f}s', flush=True)
    acc = {k: np.array([np.concatenate(v[p]).mean() * 100 for p in people]) for k, v in hit.items()}

    # learning rate and steps from the people of the other folds
    kf, per, chosen = fold_of[list(people)], {}, {}
    per['population'] = acc['full', 0, 0, 'same']
    grid = [(lr, s) for lr in LRS for s in STEPS]
    for mode in MODES:
        for cond in ('same', 'separate'):
            v = np.empty(len(kf))
            for k in np.unique(kf):
                others = kf != k if (kf != k).any() else kf == k
                b = max(grid, key=lambda g: acc[(mode, *g, cond)][others].mean())
                v[kf == k] = acc[(mode, *b, cond)][kf == k]
                chosen[f'{mode}|{cond}|{k}'] = b
            per[f'{mode}|{cond}'] = v
    per['centre|separate'], per['centre|same_images'] = acc['center_full', 0, 0, 'separate'], acc['center_full', 0, 0, 'same']

    # the classifier alone, on the same images
    for cond in ('same', 'separate'):
        v = []
        for p in people:
            c, l, ok = C[int(fold_of[p]), 'full'], S['chosen'][fold_of[p]]['lam'][f'head|{cond}'], []
            u = lambda r: np.hstack([(o.X[r] - c['mu']) / c['sd'] / np.sqrt(o.X.shape[1]), np.ones((len(r), 1))])
            z = lambda r: logits((c['W'], c['b']), o.X[r])
            for s in series[p]:
                e, Ue = ex[p, s], u(ex[p, s])
                g = solve_each((Ue @ Ue.T)[None], z(e)[None], np.eye(o.K)[o.E[e]][None], l)[0]
                q = np.concatenate([te[p, a] for a in series[p] if (a == s) == (cond == 'same')])
                ok.append((z(q) + u(q) @ Ue.T @ g).argmax(1) == o.E[q])
            v.append(np.concatenate(ok).mean() * 100)
        per[f'head|{cond}'] = np.array(v)
    J = dict(dataset=ds, features=os.path.basename(path), seed=seed, people=len(per['population']), n_test=int(sum(len(v) for v in te.values())),
             steps=STEPS, learning_rates=LRS, chosen={k: list(v) for k, v in chosen.items()},
             grid={'|'.join(map(str, k)): round(float(v.mean()), 3) for k, v in acc.items()},
             per_person={k: [round(float(x), 5) for x in v] for k, v in per.items()})
    json.dump(J, open(out, 'w'), indent=1)
    return J


if __name__ == '__main__':
    a = sys.argv[1:]
    n = int(os.environ.get('PEOPLE', 0))
    J = main(*a[:6], int(a[6]) if len(a) > 6 else 0, range(n) if n else None)
    g = {k: np.mean(v) for k, v in J['per_person'].items()}
    print({k: round(v - g['population'], 1) if k != 'population' else round(v, 1) for k, v in g.items()})
