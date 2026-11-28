# The operating-point knobs of the supervised classifier (sup3.py) applied to a saved rl3 policy's own L3 output:
# a threshold on 1 - p(leave) and a threshold on paint's share of the acting probability, instead of the plain
# argmax the agents play. Asks whether the score-input clone (0 PPO updates), given the same two knobs that made the
# token classifier work, closes its gap to the PPO agent; and whether the agent itself gains from them.
# Cross-fitted like rl3: each train slide is played by the fold policy that did not see it (L6 screen = that
# policy's greedy L6 decision); "in-sample" = the all-train policy on every train slide. Saved in rl3's layout
# (search/knob_NAME/res.pkl, runs 'argmax', 't0.25_p0.9', ...), so evalx scores any point with the exact scorer.
# Usage: python -m experiments.rlpolicy.knobs --run or2_e_c0@lam0.3

import argparse
import os
import pickle

import numpy as np
import torch

from experiments.rlpolicy import rl3
from experiments.rlpolicy import sim as S
from experiments.rlpolicy import where as W
from experiments.rlpolicy.sup3 import PAINTS, THRS, decide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='SEARCH@RUN of an rl3 search')
    ap.add_argument('--keep', nargs='*', default=[], help='operating points whose played routes are saved (the others are only printed)')
    a = ap.parse_args()
    name, rk = a.run.split('@')
    run = pickle.load(open(f'{W.ROOT}/search/{name}/res.pkl', 'rb'))['runs'][rk]
    rl3.SEG3 = run.get('seg3')
    slides = S.load('train', 't1')
    fold = W.folds()
    folds = [rl3.nets_of(sd) for sd in run['fold_nets']]
    full = rl3.nets_of(run['nets'])
    rows = []
    with torch.no_grad():
        for s in slides:
            x6, x3 = rl3.states(s, run['state'], run['tok6'])
            out = []
            for nets in (folds[fold[s.name]], full):
                scr = (nets.pi6(x6)[:, 0] >= 0).numpy()
                out.append((scr, torch.softmax(nets.pi3(x3), 1).numpy()))
            rows.append(out)

    def play(s, scr, p, thr, tp):
        a3 = np.zeros(len(scr), np.int64)
        a3[scr] = decide(p[scr], thr, tp)
        return rl3.route(s, scr, a3)

    rule = [S.rule(s) for s in slides]
    tum = [i for i, s in enumerate(slides) if s.tumour]
    fmt = lambda m: f"{m['sec']:.3f} s  Dice {m['dice']:.4f}  FROC {m['froc']:.4f}  L3 {m['l3']:.0f}  L2 {m['l2']:.0f}  paint {m['paint']:.1f}  FP {m['fp']:.2f}"
    print('rule            ', fmt(S.summarise(rule)), flush=True)
    res = dict(names=[s.name for s in slides], rule=rule, runs={}, args=vars(a))
    for thr, tp in [(t, q) for q in PAINTS for t in THRS]:
        cv = [play(s, r[0][0], r[0][1], thr, tp) for s, r in zip(slides, rows)]
        ins = S.summarise([play(s, r[1][0], r[1][1], thr, tp) for s, r in zip(slides, rows)])
        key = (thr if thr == 'argmax' else f't{thr}') + ('' if tp == 0.5 else f'_p{tp}')
        print(f'{key}: cross-fitted {fmt(S.summarise(cv))}  lost {sum(max(0, rule[i]["found"] - cv[i]["found"]) for i in tum)}  gained '
              f'{sum(max(0, cv[i]["found"] - rule[i]["found"]) for i in tum)}  | in-sample Dice {ins["dice"]:.4f}  FROC {ins["froc"]:.4f}  L2 {ins["l2"]:.0f}', flush=True)
        if key in a.keep:
            res['runs'][key] = dict(cv=cv, nets=None, state=f"{a.run} with thresholds {thr} / paint share {tp}", tok6=None, seg3=run.get('seg3'))
    out_dir = f'{W.ROOT}/search/knob_{name}'
    os.makedirs(out_dir, exist_ok=True)
    pickle.dump(res, open(f'{out_dir}/res.pkl', 'wb'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
