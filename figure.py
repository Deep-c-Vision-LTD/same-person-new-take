#!/usr/bin/env python3
"""Figure 1 of the letter: protocol, what a new take costs, and what more takes buy.

usage: python3 figure.py <summary.json> <kdef_root> <out.pdf>
"""
import json
import os
import sys

import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

J, root, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
BLUE, ORANGE, INK, SOFT, GRAY, GRID = '#257de0', '#f47230', '#191919', '#666666', '#9a9a9a', '#e7e7e7'
LOOK = {'raw': (GRAY, 'D', 'fusion'), 'head': (ORANGE, '^', 'fine-tuning'), 'centre': (BLUE, 'o', 'centering'), 'center_comp': (INK, 's', 'ours')}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': SOFT})
W, H = 7.16, 1.60
fig = plt.figure(figsize=(W, H))
title = lambda x, s: fig.text(x / W, 0.985, s, fontsize=8, va='top', ha='left')


def plain(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, pad=2, labelsize=7.2)
    ax.grid(axis='y', color=GRID, lw=0.5), ax.set_axisbelow(True)


def spread(v, least):
    """label heights at least `least` apart, as close to v as the order allows"""
    o = sorted(range(len(v)), key=lambda i: v[i])
    y = [v[i] for i in o]
    for _ in range(200):
        for a in range(len(y) - 1):
            d = least - (y[a + 1] - y[a])
            if d > 1e-6:
                y[a], y[a + 1] = y[a] - d / 2, y[a + 1] + d / 2
    r = [0.0] * len(v)
    for i, a in zip(o, y):
        r[i] = a
    return r


# (a) protocol
title(0.01, '(a) One test photo, two sources of labels')
ph, gap, y0 = 0.86, 0.22, 0.45                     # inches
ids = [('AM28ANS', 'Labeled image,\nsame take'), ('AM28ANHL', 'Test photo'), ('BM28ANS', 'Labeled image,\nnew take')]
for k, (n, lab) in enumerate(ids):
    im = Image.open(os.path.join(root, n[:4], n + '.JPG')).convert('RGB').crop((0, 130, 562, 692)).resize((420, 420), Image.LANCZOS)
    ax = fig.add_axes([(0.02 + k * (ph + gap)) / W, y0 / H, ph / W, ph / H])
    ax.imshow(im)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK), s.set_linewidth(0.6)
    ax.set_xlabel(lab, fontsize=7.5, labelpad=3)
for a, b, s in ((0, 1, 1), (2, 1, -1)):
    x1, x2 = 0.02 + a * (ph + gap) + (ph if s > 0 else 0), 0.02 + b * (ph + gap) + (0 if s > 0 else ph)
    y = (y0 + ph / 2) / H
    fig.add_artist(FancyArrowPatch(((x1 + s * 0.02) / W, y), ((x2 - s * 0.02) / W, y), arrowstyle='-|>', mutation_scale=7, lw=1, color=INK, shrinkA=0, shrinkB=0))

# (b) same methods, same test images, two sources of labels (`separate` in the files is the new take)
title(3.42, '(b) What a new take costs')
top = 1.08 * max(J[d]['mean'][m]['same'][0] for d in ('kdef', 'cremad') for m in LOOK)
for k, (d, name) in enumerate((('kdef', 'KDEF'), ('cremad', 'CREMA-D'))):
    ax = fig.add_axes([(3.70 + 0.80 * k) / W, 0.32 / H, 0.66 / W, 1.02 / H])
    end = {}
    for m, (c, mk, lab) in LOOK.items():
        v = [J[d]['mean'][m][x][0] for x in ('same', 'separate')]
        ax.plot([0, 1], v, '-', color=c, lw=1.4, marker=mk, ms=4, mec='white', mew=0.5, zorder=4 if m == 'center_comp' else 3, clip_on=False)
        end[m] = v[1]
    ax.set_xlim(-0.14, 1.14), ax.set_ylim(0, top)
    ax.set_xticks([0, 1]), ax.set_xticklabels(['same\ntake', 'new\ntake'], linespacing=0.9)
    plain(ax)
    ax.tick_params(axis='x', labelsize=6.8, length=0)
    ax.set_title(name, fontsize=7.5, pad=1)
    if k == 0:
        ax.set_ylabel('Gain (points)', fontsize=7.5, labelpad=2)
    else:
        ax.set_yticklabels([])
        for (m, (c, _, lab)), y in zip(LOOK.items(), spread(list(end.values()), 0.092 * top)):
            ax.annotate(lab, (1, y), xytext=(6, 0), textcoords='offset points', fontsize=7.2, va='center', annotation_clip=False)

# (c) label budget on video
title(5.60, '(c) More takes (CREMA-D)')
ax = fig.add_axes([5.86 / W, 0.32 / H, 1.27 / W, 1.02 / H])
b, ks = J['cremad']['mean']['curve'], (1, 2, 3, 5, 10)
for m, key in (('head', 'head'), ('centre', 'center'), ('center_comp', 'center_comp')):
    c, mk, lab = LOOK[m]
    v = [b[key][str(k)] for k in ks]
    ax.fill_between(ks, [u[1] for u in v], [u[2] for u in v], color=c, alpha=0.12, lw=0)
    ax.plot(ks, [u[0] for u in v], '-', color=c, lw=1.4, marker=mk, ms=4, mec='white', mew=0.5, zorder=3)
ax.set_xticks(ks), ax.set_xlim(0.5, 10.5)
lo, hi = (f(b[m][str(k)][i] for m in ('head', 'center', 'center_comp') for k in ks) for f, i in ((min, 1), (max, 2)))
ax.set_ylim(max(0, lo - 1), hi + 0.5), ax.set_yticks([v for v in range(0, 30, 3) if max(0, lo - 1) <= v <= hi + 0.5])
plain(ax)
fig.text((5.86 + 0.63) / W, 0.05 / H, 'Takes per expression', fontsize=7.5, ha='center')
fig.savefig(out, dpi=300)
