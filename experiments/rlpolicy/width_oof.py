# The size filter of width_filter.py, out of fold: on the train slides, each policy's cross-fitted route (the slide
# played by the policy trained without its fold, saved by rl3 as `cv`) is turned into its map with the out-of-fold
# dense level-2 map of the segmenter (exact.py's construction: dense map on the segmented units, painted units at 1),
# and predicted components whose long axis is under each size are removed. So the size can be chosen here, not on test.
# Usage: python -m experiments.rlpolicy.width_oof --runs SEARCH@RUN ... --sizes 200 100 50 --out FILE.md

import argparse
import pickle
from functools import partial
from multiprocessing import get_context

import numpy as np
from skimage import measure

from experiments.pfa_scannet import clean_sweep as CS
from experiments.rlcascade import cascade as C
from experiments.rlcascade import fast_score as FS
from experiments.rlpolicy import sim as S
from experiments.rlpolicy import where as W
from experiments.rlpolicy.simtab import DENSE
from experiments.rlprobe import score as RS
from utils.segmentation_metrics import froc as froc_of

L5 = CS.L5


def job(item, thr, seed, sizes):
    name, routes = item
    gt, mpp = FS.gt_of(name)
    out = {}
    for k, r in routes.items():
        m = RS.as_loaded(C.route_map(DENSE['train'], name, dict(zoom=r['zoom'], paint=r['paint'])).astype(np.float32), gt['shape'])
        lab, mx, pos, area, touched = CS.component_table(m, thr, gt['eval_mask'])
        axis = np.zeros(len(mx))
        for q in measure.regionprops(lab):
            axis[q.label - 1] = q.axis_major_length * mpp * L5
        var = [('raw', np.ones(len(mx), bool)), ('seed', mx >= seed)]
        for u in sizes:
            var += [(f'wide{u:.0f}', axis >= u), (f'seed+wide{u:.0f}', (mx >= seed) & (axis >= u))]
        rec = {}
        for key, keep in var:
            ids = np.flatnonzero(keep)
            cands = [(float(mx[i]), float(pos[i][1] * L5 + L5 / 2), float(pos[i][0] * L5 + L5 / 2)) for i in ids]
            v = dict(froc=CS.fp_tp_probs(cands, gt['mask'] is not None, gt['eval_mask'], gt['itcs'], L5), fp=int((keep & ~touched).sum()))
            if gt['mask'] is not None:
                v['dice'] = float(CS.dice(np.concatenate([[False], keep])[lab], gt['mask'] > 0))
                v['hit'] = int(sum(x > 0 for x in v['froc'][1]))
            rec[key] = v
        out[k] = rec
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--thr', type=float, default=0.4)
    ap.add_argument('--seed', type=float, default=0.9)
    ap.add_argument('--sizes', nargs='+', type=float, default=[200.0, 100.0, 50.0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    slides = S.load('train', None)
    names = [s.name for s in slides]
    routes = {s.name: {'rule': S.rule(s)} for s in slides}
    keys = ['rule']
    for spec in a.runs:
        name, rk = spec.split('@')
        res = pickle.load(open(f'{W.ROOT}/search/{name}/res.pkl', 'rb'))
        assert res['names'] == names, spec
        keys.append(f'{name} {rk}')
        for n, r in zip(names, res['runs'][rk]['cv']):
            routes[n][keys[-1]] = r
    with get_context('fork').Pool(a.workers) as pool:
        sc = dict(pool.imap_unordered(partial(job, thr=a.thr, seed=a.seed, sizes=a.sizes), routes.items(), chunksize=2))
    var = ['raw', 'seed'] + [f'{p}wide{u:.0f}' for u in a.sizes for p in ('', 'seed+')]
    L = [f'## {len(names)} train slides, cross-fitted routes on the out-of-fold dense maps; map threshold {a.thr}; seed = maximum >= {a.seed}; wideN = long axis >= N um', '']
    for k in keys:
        L += [f'### {k}', '', '| components kept | Dice | FROC | FP comps/slide | lesions hit |', '|---|---|---|---|---|']
        for v in var:
            d = [sc[n][k][v]['dice'] for n in names if 'dice' in sc[n][k][v]]
            L.append(f"| {v} | {np.mean(d):.4f} | {froc_of([sc[n][k][v]['froc'] for n in names])[0]:.4f} | {np.mean([sc[n][k][v]['fp'] for n in names]):.2f} | {sum(sc[n][k][v].get('hit', 0) for n in names)} |")
        L.append('')
    open(a.out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
