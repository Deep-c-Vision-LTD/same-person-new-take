#!/usr/bin/env python3
"""Cut an aligned face crop from three frames of every CREMA-D clip.

usage: python3 -I 03_cremad_frames.py frames <video_dir> <frame_dir>
       cremad_eyes.swift on these frames, for the eye positions (cremad_eyes.csv, kept with the code)
       python3 -I 03_cremad_frames.py crops <video_dir> <cremad_eyes.csv> <crop_dir>

Frames at 20, 50 and 80% of the clip. Every frame is rotated, scaled and cropped on its own, so that
the two eyes fall on the same two points of the 256 x 256 crop. An example and a test image from one
clip therefore share no crop box. (The first version cut all frames of a clip with one box. Examples
from the tested clip then had the framing of the test image, which made their gain too large.) A
frame in which no face was found takes the mean eye positions of the other frames of its clip; a clip
without any face is left out, like the clips in LEFT_OUT.
"""
import collections
import glob
import os
import re
import sys
import time
from multiprocessing import Pool

sys.path.append(os.path.expanduser('~/Library/Python/3.9/lib/python/site-packages'))
import cv2
import numpy as np

PAT = re.compile(r'^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2,3})$')
FRAMES = {0: 0.20, 2: 0.50, 4: 0.80}
EYES, SIDE = np.array([[0.375, 0.40], [0.625, 0.40]]), 256
LEFT_OUT = {                       # recordings under two names, found by picture and sound, and damaged clips
    '1006_TIE_HAP_XX': 'the recording of 1006_TIE_NEU_XX',
    '1013_WSI_SAD_XX': 'the recording of 1013_WSI_DIS_XX',
    '1017_IWW_ANG_XX': 'the same recording as 1017_IWW_FEA_XX, right name unknown',
    '1017_IWW_FEA_XX': 'the same recording as 1017_IWW_ANG_XX, right name unknown',
    '1017_IWL_ANG_XX': 'the same recording as 1017_IWL_FEA_XX, right name unknown',
    '1017_IWL_FEA_XX': 'the same recording as 1017_IWL_ANG_XX, right name unknown',
    '1056_TAI_ANG_XX': 'the recording of 1056_MTI_ANG_XX, by the words spoken',
    '1045_IWL_DIS_XX': 'the recording of 1045_ITH_DIS_XX, by the words spoken',
    '1064_TIE_SAD_XX': 'ends after 0.6 s, before the sentence',
    '1020_IEO_ANG_LO': 'the same recording as 1020_IEO_ANG_MD',
    '1028_IEO_HAP_LO': 'the same recording as 1028_IEO_HAP_MD',
    '1035_IEO_DIS_LO': 'the same recording as 1035_IEO_DIS_MD',
    '1048_IEO_FEA_LO': 'the same recording as 1048_IEO_FEA_MD',
    '1047_IEO_FEA_LO': 'the recording of 1047_IEO_NEU_XX',
    '1047_IEO_SAD_LO': 'contains 1047_IEO_FEA_LO and 1047_IEO_HAP_HI',
    '1064_IEO_DIS_MD': 'five emotions in 62 s',
    '1072_IEO_DIS_MD': 'consists of 1072_IEO_ANG_LO and 1072_IEO_ANG_MD',
}


def read(path):
    """the three frames, or none for a clip of fewer than 10 frames"""
    cv2.setNumThreads(1)
    c, f = cv2.VideoCapture(path), []
    while True:
        r, im = c.read()
        if not r:
            break
        f.append(im)
    c.release()
    return {k: f[int(t * (len(f) - 1))] for k, t in FRAMES.items()} if len(f) >= 10 else {}


def save_frames(a):
    path, out = a
    n, f = os.path.basename(path)[:-4], read(path)
    for k, im in f.items():
        cv2.imwrite(os.path.join(out, f'{n}_{k}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return n, len(f)


def save_crops(a):
    path, eyes, out = a
    n, outside = os.path.basename(path)[:-4], []
    for k, im in read(path).items():
        (x1, y1), (x2, y2) = eyes[k]
        # the similarity that sends the two eyes to their two points: complex numbers, z -> s z + t
        a, b, u, v = complex(x1, y1), complex(x2, y2), *(complex(*e) * SIDE for e in EYES)
        s = (v - u) / (b - a)
        t = u - s * a
        M = np.array([[s.real, -s.imag, t.real], [s.imag, s.real, t.imag]])
        c = cv2.warpAffine(im, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(os.path.join(out, f'{n}_{k}.jpg'), c, [cv2.IMWRITE_JPEG_QUALITY, 95])
        outside.append(1 - cv2.warpAffine(np.ones(im.shape[:2], np.float32), M, (SIDE, SIDE)).mean())
    return outside


if __name__ == '__main__':
    mode, videos, out = sys.argv[1], sys.argv[2], sys.argv[-1]
    os.makedirs(out, exist_ok=True)
    clips = sorted(p for p in glob.glob(os.path.join(videos, '*.flv')) if PAT.match(os.path.basename(p)[:-4]))
    t0 = time.time()
    with Pool(int(os.environ.get('NJ', 8))) as pool:
        if mode == 'frames':
            R = pool.map(save_frames, [(p, out) for p in clips], chunksize=16)
            print(f'{len(R)} clips, three frames each in {time.time() - t0:.0f}s; unreadable:', [n for n, k in R if not k])
        else:
            E = collections.defaultdict(dict)
            for line in open(sys.argv[3]):
                n, *v = line.strip().split(',')
                if v:
                    E[n[:-2]][int(n[-1])] = np.array(v, float).reshape(2, 2)
            use = [p for p in clips if os.path.basename(p)[:-4] in E and os.path.basename(p)[:-4] not in LEFT_OUT]
            filled = [n for n, e in E.items() if len(e) < len(FRAMES)]
            for n in filled:
                E[n].update({k: np.mean(list(E[n].values()), 0) for k in set(FRAMES) - set(E[n])})
            R = np.concatenate(pool.map(save_crops, [(p, E[os.path.basename(p)[:-4]], out) for p in use], chunksize=16))
            print(f'{len(use)} of {len(clips)} clips, {len(R)} crops in {time.time() - t0:.0f}s; left out by name {len(LEFT_OUT)}, no face or unreadable',
                  sorted({os.path.basename(p)[:-4] for p in clips} - set(E)), '; eyes filled in for', filled)
            print(f'crops that reach beyond the picture by more than 1% of their area: {(R > 0.01).sum()}, by more than 5%: {(R > 0.05).sum()}, largest {R.max():.2f}')
