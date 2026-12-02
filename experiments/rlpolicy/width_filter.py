# Does dropping small predicted components help? From the maps the timed runs wrote: every connected component of
# the map at --thr (the scorer's level-5 raster, as fourway.py / clean_sweep) whose long axis is under --min_um
# (default 200 um, the size below which CAMELYON16 does not count a lesion) is removed, and Dice and FROC are
# recomputed, alone and on top of the usual cleaning (components whose maximum reaches --seed). One fixed size,
# not a sweep: the rule is chosen beforehand, these are test maps.
# Usage: python -m experiments.rlpolicy.width_filter --runs NAME=DIR ... --out FILE.md

import argparse
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
import openslide
from skimage import measure

from experiments.pfa_scannet import clean_sweep as CS
from utils.segmentation_metrics import froc as froc_of

L5 = CS.L5


def one(n, maps, thr, seed, min_um):
    gt = CS.ground_truth(n)
    mpp = float(openslide.OpenSlide(CS.slide_path(n)).properties.get('openslide.mpp-x', 0.243))
    m = CS.load_map(os.path.join(maps, n + '.npz'), gt['shape'])
    lab, mx, pos, area, touched = CS.component_table(m, thr, gt['eval_mask'])
    axis = np.zeros(len(mx))
    for q in measure.regionprops(lab):
        axis[q.label - 1] = q.axis_major_length * mpp * L5
    out = {}
    for key, keep in (('raw', np.ones(len(mx), bool)), ('seed', mx >= seed), ('wide', axis >= min_um), ('seed+wide', (mx >= seed) & (axis >= min_um))):
        ids = np.flatnonzero(keep)
        cands = [(float(mx[i]), float(pos[i][1] * L5 + L5 / 2), float(pos[i][0] * L5 + L5 / 2)) for i in ids]
        rec = dict(froc=CS.fp_tp_probs(cands, gt['mask'] is not None, gt['eval_mask'], gt['itcs'], L5), fp=int((keep & ~touched).sum()), n=int(keep.sum()))
        if gt['mask'] is not None:
            pm = np.concatenate([[False], keep])[lab]
            rec['dice'] = float(CS.dice(pm, gt['mask'] > 0))
            rec['hit'] = int(sum(v > 0 for v in rec['froc'][1]))
        out[key] = rec
    out['small_removed'] = (int((axis < min_um).sum()), int(((axis < min_um) & touched).sum()))      # components under the size, and how many of them lie on a lesion
    return n, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--thr', type=float, default=0.4)
    ap.add_argument('--seed', type=float, default=0.9)
    ap.add_argument('--min_um', type=float, default=200.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    dirs = dict(r.split('=', 1) for r in a.runs)
    first = next(iter(dirs))
    names = sorted(f[:-4] for f in os.listdir(dirs[first]) if f.endswith('.npz'))
    keys = ('raw', 'seed', 'wide', 'seed+wide')
    L = [f'## {len(names)} test slides; map threshold {a.thr}; seed = components whose maximum reaches {a.seed}; wide = components whose long axis is at least {a.min_um:.0f} um', '',
         '| run | ' + ' | '.join(f'Dice {k}' for k in keys) + ' | ' + ' | '.join(f'FROC {k}' for k in keys) + ' | ' + ' | '.join(f'FP comps/slide {k}' for k in keys)
         + ' | ' + ' | '.join(f'lesions hit {k}' for k in keys) + ' | comps under the size per slide (on a lesion) |', '|' + '---|' * 18]
    with Pool(a.workers) as pool:
        for run, d in dirs.items():
            sc = dict(pool.imap_unordered(partial(one, maps=d, thr=a.thr, seed=a.seed, min_um=a.min_um), names))
            cell = lambda f: ' | '.join(f(k) for k in keys)
            dice = lambda k: f"{np.mean([sc[n][k]['dice'] for n in names if 'dice' in sc[n][k]]):.4f}"
            fr = lambda k: f"{froc_of([sc[n][k]['froc'] for n in names])[0]:.4f}"
            fp = lambda k: f"{np.mean([sc[n][k]['fp'] for n in names]):.2f}"
            hit = lambda k: f"{sum(sc[n][k].get('hit', 0) for n in names)}"
            sm = np.array([sc[n]['small_removed'] for n in names], float)
            L.append(f'| {run} | {cell(dice)} | {cell(fr)} | {cell(fp)} | {cell(hit)} | {sm[:, 0].mean():.2f} ({sm[:, 1].mean():.2f}) |')
            print(L[-1], flush=True)
    open(a.out, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
