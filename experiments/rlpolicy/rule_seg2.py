# The fixed-threshold cascade on BOTH kinds of score of one token head (sim.rule_seg2): segment a screened unit when a
# token-score summary (top-4 mean, top-16 mean, max or mean of its token probabilities) reaches ta, joined by 'or' /
# 'and' with its unit probability reaching tb; paint when its core probability reaches tc. A threshold above 1 switches
# that score off, so the single-score rules of rule_seg.py are inside the grid. Everything is out of fold (the head's
# train predictions are out of fold); the pick is the usual one: fastest estimated seconds with at most one lesion lost
# and Dice / FROC not below the supervised rule, else fewest lesions lost. No test read.
# Usage: python -m experiments.rlpolicy.rule_seg2 --tag s2w [--workers 16] [--keep KEY ...]
# Keys: top4_z0.05_c0.99_b1e-06_or

import argparse
import os
import pickle
from multiprocessing import get_context

from experiments.rlpolicy import sim as S
from experiments.rlpolicy import where as W

OFF = 2.0
TA = dict(s_top4=(0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, OFF),
          s_top16=(0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, OFF),
          s_max=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, OFF),
          s_mean=(0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, OFF))
TB = (1e-7, 3e-7, 1e-6, 2e-6, 3e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, OFF)
TC = (0.9, 0.99)
SLIDES = None


def one(c):
    key, ta, tb, tc, mode = c
    return [S.rule_seg2(s, key, ta, tb, tc, mode) for s in SLIDES]


def name(c):
    key, ta, tb, tc, mode = c
    return f'{key[2:]}_z{ta}_c{tc}_b{tb}_{mode}'


def main():
    global SLIDES
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--keep', nargs='*', default=[])
    a = ap.parse_args()
    SLIDES = S.load('train', 't1')
    for s in SLIDES:
        s.add_tok3(a.tag, 's')
    rule = [S.rule(s) for s in SLIDES]
    tum = [i for i, s in enumerate(SLIDES) if s.tumour]
    r = S.summarise(rule)
    print(f"rule: {r['sec']:.3f} s  Dice {r['dice']:.4f}  FROC {r['froc']:.4f}  L2 {r['l2']:.0f}", flush=True)
    combos = []
    for key, tas in TA.items():
        for ta in tas:
            for tb in TB:
                for mode in ('or', 'and'):
                    if mode == 'and' and OFF in (ta, tb):
                        continue                      # 'and' with a switched-off score routes nothing
                    if ta == OFF and (tb == OFF or key != 's_top4'):
                        continue                      # the unit-only rule once, not once per summary
                    combos += [(key, ta, tb, tc, mode) for tc in TC]
    if a.keep:
        combos = [c for c in combos if name(c) in a.keep]
    with get_context('fork').Pool(a.workers) as pool:
        outs = pool.map(one, combos, chunksize=4)
    rows = []
    for c, cv in zip(combos, outs):
        m = S.summarise(cv)
        lost = sum(max(0, rule[i]['found'] - cv[i]['found']) for i in tum)
        rows.append((name(c), m, lost, cv))
    fmt = lambda n, m, lost: f"{n}: {m['sec']:.3f} s  Dice {m['dice']:.4f}  FROC {m['froc']:.4f}  L2 {m['l2']:.0f}  paint {m['paint']:.1f}  lost {lost}"
    ok = sorted([x for x in rows if x[2] <= 1 and x[1]['dice'] >= r['dice'] and x[1]['froc'] >= r['froc']], key=lambda x: x[1]['sec'])
    print(f'{len(rows)} settings, {len(ok)} with at most 1 lesion lost and Dice / FROC not below the rule', flush=True)
    for kind, sel in (('token score only', lambda n: n.endswith(f'_b{OFF}_or')), ('unit probability only', lambda n: f'_z{OFF}_' in n),
                      ('or', lambda n: n.endswith('_or') and f'_b{OFF}_' not in n and f'_z{OFF}_' not in n), ('and', lambda n: n.endswith('_and'))):
        best = [x for x in ok if sel(x[0])][:5]
        print(f'-- best with {kind}:')
        for n, m, lost, _ in best:
            print('  ' + fmt(n, m, lost), flush=True)
    for lim in (0, 2, 3):                             # the frontier at other lesion budgets, for context only
        alt = sorted([x for x in rows if x[2] <= lim and x[1]['dice'] >= r['dice'] and x[1]['froc'] >= r['froc']], key=lambda x: x[1]['sec'])[:3]
        print(f'-- fastest with at most {lim} lost:')
        for n, m, lost, _ in alt:
            print('  ' + fmt(n, m, lost), flush=True)
    if ok:
        print('PICK ' + fmt(*ok[0][:3]), flush=True)
    if a.keep:
        res = dict(names=[s.name for s in SLIDES], rule=rule, args=vars(a),
                   runs={n: dict(cv=cv, nets=None, state=f'fixed thresholds on two scores of token head {a.tag}: {n}', tok6=None, seg3=a.tag) for n, m, lost, cv in rows})
        os.makedirs(f'{W.ROOT}/search/rule2_{a.tag}', exist_ok=True)
        pickle.dump(res, open(f'{W.ROOT}/search/rule2_{a.tag}/res.pkl', 'wb'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
