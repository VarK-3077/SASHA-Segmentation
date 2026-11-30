# The supervised cascade with the token-head encoder: the cascade's fixed rule, but its L3 decision reads the
# segmenter-labelled token head (1 x 1 projection, 3 x 3 conv, 1 x 1 hidden, token logits and a unit MLP on
# mean || max) instead of the older supervised unit head. Segment when that head's unit probability reaches tz,
# paint when its core probability reaches tc; L6 screen and border tracing unchanged; no learned policy.
# Out of fold by construction (the head's train predictions are out of fold). Every (tz, tc) is printed; the ones
# named in --keep are saved in rl3's layout (search/rule_TAG/res.pkl, keys z0.3_c0.99) for evalx.
# --key picks which of the head's outputs the zoom threshold reads (its unit probability, or a summary of its token
# scores: top-4 mean, top-16 mean, max, mean); the core threshold always reads its core probability.
# Usage: python -m experiments.rlpolicy.rule_seg --tag s2 [--key s_top4] [--keep z0.3_c0.99 ...]

import argparse
import os
import pickle

from experiments.rlpolicy import sim as S
from experiments.rlpolicy import where as W

TZ = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TC = (0.9, 0.99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='s2')
    ap.add_argument('--key', default='s_unit', help="the head output the zoom threshold reads: s_unit, s_top4, s_top16, s_max or s_mean")
    ap.add_argument('--keep', nargs='*', default=[])
    ap.add_argument('--tz', nargs='*', type=float, default=list(TZ), help='zoom thresholds to sweep')
    ap.add_argument('--tc', nargs='*', type=float, default=list(TC), help='paint thresholds on the core probability (above 1 = never paint)')
    a = ap.parse_args()
    slides = S.load('train', 't1')
    for s in slides:
        s.add_tok3(a.tag, 's')
    rule = [S.rule(s) for s in slides]
    tum = [i for i, s in enumerate(slides) if s.tumour]
    fmt = lambda m: f"{m['sec']:.3f} s  Dice {m['dice']:.4f}  FROC {m['froc']:.4f}  L3 {m['l3']:.0f}  L2 {m['l2']:.0f}  paint {m['paint']:.1f}  FP {m['fp']:.2f}"
    print('rule            ', fmt(S.summarise(rule)), flush=True)
    res = dict(names=[s.name for s in slides], rule=rule, runs={}, args=vars(a))
    for tc in a.tc:
        for tz in a.tz:
            cv = [S.rule_seg(s, tz, tc, key=a.key) for s in slides]
            m = S.summarise(cv)
            key = f'z{tz}_c{tc}'
            print(f'{key}: cross-fitted {fmt(m)}  lost {sum(max(0, rule[i]["found"] - cv[i]["found"]) for i in tum)}  gained '
                  f'{sum(max(0, cv[i]["found"] - rule[i]["found"]) for i in tum)}  | in-sample Dice {m["dice"]:.4f}  FROC {m["froc"]:.4f}  L2 {m["l2"]:.0f}', flush=True)
            if key in a.keep:
                res['runs'][key] = dict(cv=cv, nets=None, state=f'fixed thresholds on token head {a.tag}: {a.key} >= {tz}, core >= {tc}', tok6=None, seg3=a.tag)
    if a.keep:      # a sweep that keeps nothing only prints, so it never overwrites saved routes
        out_dir = f'{W.ROOT}/search/rule_{a.tag}' + ('' if a.key == 's_unit' else '_' + a.key[2:])
        os.makedirs(out_dir, exist_ok=True)
        pickle.dump(res, open(f'{out_dir}/res.pkl', 'wb'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
