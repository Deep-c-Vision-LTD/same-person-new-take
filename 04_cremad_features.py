#!/usr/bin/env python3
"""Embed the aligned CREMA-D crops with one frozen encoder.

usage: python3 -I 04_cremad_features.py <clip|siglip|ferv|dino> <crop_dir> <out.npz> [IEO]
Sentence IEO (recorded at several intensities) is skipped, or with IEO the only one used.
Single precision: in half precision on Apple's GPU, DINOv2 returns wrong features. A few images are
embedded on the CPU as well, and the script stops if the two results differ.
"""
import glob
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.expanduser('~/Library/Python/3.9/lib/python/site-packages'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

which, src, out = sys.argv[1:4]
ieo = sys.argv[4:] == ['IEO']
PAT = re.compile(r'^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2,3})_(\d)\.jpg$')
rows = []
for p in glob.glob(os.path.join(src, '*.jpg')):
    a, s, e, lev, k = PAT.match(os.path.basename(p)).groups()
    if (s == 'IEO') == ieo and k in '024':
        rows.append((a, s, e, int(k), lev, p))
rows.sort()
assert len({r[:5 if ieo else 4] for r in rows}) == len(rows), 'an actor repeats a sentence and emotion'
dev = torch.device('mps')
if which == 'clip':
    from transformers import CLIPModel, CLIPProcessor
    mid = 'openai/clip-vit-large-patch14'
    ip, net, size = CLIPProcessor.from_pretrained(mid).image_processor, CLIPModel.from_pretrained(mid), 224
    f = lambda x: net.get_image_features(pixel_values=x)
elif which == 'siglip':
    from transformers import SiglipModel, SiglipProcessor
    mid = 'google/siglip-large-patch16-256'
    ip, net, size = SiglipProcessor.from_pretrained(mid).image_processor, SiglipModel.from_pretrained(mid), 256
    f = lambda x: net.get_image_features(pixel_values=x)
elif which == 'ferv':
    from transformers import AutoImageProcessor, ViTForImageClassification
    mid = 'trpakov/vit-face-expression'
    ip, net, size = AutoImageProcessor.from_pretrained(mid), ViTForImageClassification.from_pretrained(mid), 224
    f = lambda x: net.vit(pixel_values=x).last_hidden_state[:, 0]
else:
    from transformers import AutoImageProcessor, Dinov2Model
    mid = 'facebook/dinov2-base'
    ip, net, size = AutoImageProcessor.from_pretrained(mid), Dinov2Model.from_pretrained(mid), 224
    f = lambda x: net(pixel_values=x).pooler_output
net = net.eval().float()
tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                T.ToTensor(), T.Normalize(ip.image_mean, ip.image_std)])
load = lambda p: tf(Image.open(p).convert('RGB'))
probe = np.linspace(0, len(rows) - 1, 24).astype(int)
with torch.no_grad():
    cpu = f(torch.stack([load(rows[j][5]) for j in probe])).numpy()
net = net.to(dev)
t0, B, feats = time.time(), 96, []
with ThreadPoolExecutor(6) as ex, torch.no_grad():
    nxt = None
    for i in range(0, len(rows), B):
        cur = nxt if nxt is not None else [ex.submit(load, r[5]) for r in rows[i:i + B]]
        nxt = [ex.submit(load, r[5]) for r in rows[i + B:i + 2 * B]]
        feats.append(f(torch.stack([c.result() for c in cur]).to(dev)).float().cpu().numpy())
        if i // B % 60 == 0:
            print(f'{which} {i + len(cur)}/{len(rows)} {time.time() - t0:.0f}s', flush=True)
X = np.concatenate(feats).astype(np.float32)
assert np.isfinite(X).all() and len(X) == len(rows)
gap = 1 - (cpu * X[probe]).sum(1) / np.linalg.norm(cpu, axis=1) / np.linalg.norm(X[probe], axis=1)
assert gap.max() < 1e-5, gap
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez(out, X=X, actor=np.array([r[0] for r in rows]), sentence=np.array([r[1] for r in rows]),
         emotion=np.array([r[2] for r in rows]), frame=np.array([r[3] for r in rows]), level=np.array([r[4] for r in rows]))
print(f'{which}: {X.shape} in {time.time() - t0:.0f}s, largest cosine distance to the CPU {gap.max():.1e}', flush=True)
