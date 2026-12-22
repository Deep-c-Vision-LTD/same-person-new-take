#!/usr/bin/env python3
"""Fetch the CREMA-D video files from the official GitHub repository and verify each one
against the SHA-256 recorded in its Git LFS pointer. Safe to stop and run again.

usage: python3 -I 00_get_cremad.py <target_dir>
Licence of the data: Open Database License 1.0 (contents: Database Contents License 1.0).
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
REPO = 'CheyneyComputerScience/CREMA-D'
RAW = f'https://raw.githubusercontent.com/{REPO}/master/VideoFlash/'
LFS = f'https://media.githubusercontent.com/media/{REPO}/master/VideoFlash/'


def get(u, tries=5):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'dataset-fetch'}), timeout=60).read()
        except Exception as e:
            err = e
            time.sleep(1.5 * 2 ** k)
    raise RuntimeError(f'{u}: {err}')


root = json.loads(get(f'https://api.github.com/repos/{REPO}/git/trees/master'))
tree = json.loads(get([e for e in root['tree'] if e['path'] == 'VideoFlash'][0]['url']))
names = sorted(e['path'] for e in tree['tree'] if re.fullmatch(r'\d{4}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2,3}\.flv', e['path']))
man_path = os.path.join(out, 'manifest.json')
man = json.load(open(man_path)) if os.path.exists(man_path) else {}


def pointer(n):
    if n not in man:
        t = get(RAW + n).decode()
        man[n] = [re.search(r'oid sha256:([0-9a-f]{64})', t).group(1), int(re.search(r'size (\d+)', t).group(1))]


def fetch(n):
    sha, size = man[n]
    p = os.path.join(out, n)
    if os.path.exists(p) and os.path.getsize(p) == size and hashlib.sha256(open(p, 'rb').read()).hexdigest() == sha:
        return 'had'
    b = get(LFS + n)
    if len(b) != size or hashlib.sha256(b).hexdigest() != sha:
        return f'BAD {n} got {len(b)} expected {size}'
    with open(p + '.part', 'wb') as f:
        f.write(b)
    os.replace(p + '.part', p)
    return 'new'


t0 = time.time()
with ThreadPoolExecutor(24) as ex:
    list(ex.map(pointer, names))
json.dump(man, open(man_path, 'w'))
print(f'{len(names)} files, {sum(v[1] for v in man.values()) / 1e9:.2f} GB, pointers read in {time.time() - t0:.0f}s', flush=True)
done, bad = 0, []
with ThreadPoolExecutor(20) as ex:
    for r in ex.map(fetch, names):
        done += 1
        if r.startswith('BAD'):
            bad.append(r)
        if done % 1000 == 0:
            print(f'{done}/{len(names)} in {time.time() - t0:.0f}s, {len(bad)} bad', flush=True)
print(f'finished: {done - len(bad)} verified, {len(bad)} bad, {time.time() - t0:.0f}s', bad[:5], flush=True)
