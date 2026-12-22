#!/usr/bin/env python3
"""run.py and center.py on the joined features of the four encoders, one example per expression.

usage: python3 joined.py <kdef|cremad> <joined features.npz> <out.json> <out_center.json> [seed]
The analysis is unchanged; only the label budgets of CREMA-D are left out to save time.
"""
import os
import sys

import center
import run

load = run.load


def one_example(ds, path):
    o = load(ds, path)
    o.budgets = ()
    return o


if __name__ == '__main__':
    ds, path, out, out2 = sys.argv[1:5]
    seed, jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 0, int(os.environ.get('NJ', 10))
    run.load = center.load = one_example
    if not os.path.exists(out):
        run.main(ds, path, out, seed, jobs)
    J = center.main(ds, path, out, out2, seed, jobs)
    print(f"{J['dataset']} {J['features']} seed {J['seed']}: {J['people']} people, {J['n_test']} test images")
