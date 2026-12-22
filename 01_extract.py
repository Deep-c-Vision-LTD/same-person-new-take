#!/usr/bin/env python3
"""Embed every KDEF photo with one frozen encoder.

usage: python3 -I 01_extract.py <clip|siglip|ferv|dino> <wide|gray> <kdef_root> <out_dir>

wide: head and shoulders. gray: the face from the brows to the chin, without color and with the
same mean and spread of brightness in every image. It holds almost no clothing and less hair, but
some hair stays visible, most of all in the half profiles. KDEF put eyes and mouth on a common
grid, so both squares are fixed and no detector is needed.

The file name encodes everything: series (A = first round, B = second round), sex,
identity, expression and angle, e.g. AF01ANFL.JPG = series A, female 01, angry, full
left profile. photos.py corrects the errors of the original release. Ten files in it are blank;
they are embedded but flagged (blank = True) and never used.
"""
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.expanduser('~/Library/Python/3.9/lib/python/site-packages'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from photos import SQUARE, files, photo

which, crop, root, out = sys.argv[1:5]
PAT = re.compile(r'^([AB])([FM])(\d\d)(AF|AN|DI|HA|NE|SA|SU)(FL|HL|S|HR|FR)$')

rows = []
for name, p in files(root).items():
    m = PAT.match(name)
    if m:
        s, sex, idn, expr, ang = m.groups()
        rows.append((sex + idn, expr, s, ang, p))
rows.sort()
assert len(rows) == 4900 and len({r[:4] for r in rows}) == 4900, len(rows)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
labels = None
if which == 'clip':
    from transformers import CLIPModel, CLIPProcessor
    mid = 'openai/clip-vit-large-patch14'
    ip = CLIPProcessor.from_pretrained(mid).image_processor
    net = CLIPModel.from_pretrained(mid).eval().to(device)
    size, f = 224, lambda x: net.get_image_features(pixel_values=x)
elif which == 'siglip':
    from transformers import SiglipModel, SiglipProcessor
    mid = 'google/siglip-large-patch16-256'
    ip = SiglipProcessor.from_pretrained(mid).image_processor
    net = SiglipModel.from_pretrained(mid).eval().to(device)
    size, f = 256, lambda x: net.get_image_features(pixel_values=x)
elif which == 'ferv':
    from transformers import AutoImageProcessor, ViTForImageClassification
    mid = 'trpakov/vit-face-expression'
    ip = AutoImageProcessor.from_pretrained(mid)
    net = ViTForImageClassification.from_pretrained(mid).eval().to(device)
    labels = [net.config.id2label[k] for k in range(net.config.num_labels)]
    size = 224

    def f(x):
        o = net(pixel_values=x, output_hidden_states=True)
        return torch.cat([net.vit.layernorm(o.hidden_states[-1])[:, 0], o.logits], 1)
elif which == 'dino':
    from transformers import AutoImageProcessor, Dinov2Model
    mid = 'facebook/dinov2-base'
    ip = AutoImageProcessor.from_pretrained(mid)
    net = Dinov2Model.from_pretrained(mid).eval().to(device)
    size, f = 224, lambda x: net(pixel_values=x).pooler_output
else:
    raise SystemExit('unknown encoder')

tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                T.ToTensor(), T.Normalize(ip.image_mean, ip.image_std)])


def load(p):
    im = photo(p)
    g = np.asarray(im.convert('L'), np.float32)
    c = im.crop(SQUARE[crop])
    if crop == 'gray':
        v = np.asarray(c.convert('L'), np.float32)
        c = Image.fromarray(np.clip((v - v.mean()) / (v.std() + 1e-6) * 50 + 128, 0, 255).astype(np.uint8)).convert('RGB')
    return tf(c), (g.mean(), g.std())


t0, feats, stats = time.time(), [], []
with ThreadPoolExecutor(3) as ex, torch.no_grad():
    for i in range(0, len(rows), 64):
        got = list(ex.map(load, [r[4] for r in rows[i:i + 64]]))
        stats += [g[1] for g in got]
        feats.append(f(torch.stack([g[0] for g in got]).to(device)).float().cpu().numpy())
X = np.concatenate(feats).astype(np.float32)
stats = np.array(stats, np.float32)
blank = stats[:, 1] < 15
assert np.isfinite(X).all() and blank.sum() == 10, blank.sum()
os.makedirs(out, exist_ok=True)
extra = {'fer_labels': np.array(labels)} if labels else {}
np.savez(os.path.join(out, f'{which}_{crop}.npz'), X=X, blank=blank, gray=stats,
         person=np.array([r[0] for r in rows]), expr=np.array([r[1] for r in rows]),
         series=np.array([r[2] for r in rows]), angle=np.array([r[3] for r in rows]), **extra)
print(f'{which} {crop}: {X.shape}, {blank.sum()} blank, {time.time() - t0:.0f}s on {device}', flush=True)
