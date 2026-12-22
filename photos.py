"""The KDEF photographs, with four errors of the original release corrected.

Names: AM31H.JPG is AM31SUHR and AF31V.JPG is AF31SAHL. In series A of man 21 the names for afraid
(AF) and sad (SA) are exchanged in all five views. All of this was found by eye; for man 21, series
B shows the two expressions under the right names.
Size: BM01ANS.JPG and BM10ANFR.JPG are uncropped scans of 633 x 970 pixels at the usual scale. They
are cropped to the common grid of 562 x 762 pixels; the corner for BM01ANS puts the eyes where they
are in the person's other frontal photographs.
"""
import glob
import os

from PIL import Image

NAMES = {'AM31H': 'AM31SUHR', 'AF31V': 'AF31SAHL'}
for view in ('FL', 'HL', 'S', 'HR', 'FR'):
    NAMES['AM21AF' + view], NAMES['AM21SA' + view] = 'AM21SA' + view, 'AM21AF' + view
CORNER = {'BM01ANS': (55, 110), 'BM10ANFR': (45, 138)}
SQUARE = {'wide': (0, 130, 562, 692), 'gray': (71, 250, 491, 670)}


def files(root):
    """corrected name, as in AF01ANFL, and path of every photograph"""
    stem = lambda p: os.path.splitext(os.path.basename(p))[0].upper()
    return {NAMES.get(stem(p), stem(p)): p for p in glob.glob(os.path.join(root, '*', '*')) if p.upper().endswith('.JPG')}


def photo(path):
    im = Image.open(path).convert('RGB')
    if im.size != (562, 762):
        x, y = CORNER[os.path.splitext(os.path.basename(path))[0].upper()]
        im = im.crop((x, y, x + 562, y + 762))
    return im
