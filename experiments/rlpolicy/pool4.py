# The supervised cascade with one change to its L3 unit head: where the head (lowsep ScreenHead, context off)
# pools each unit's projected tokens channel-wise as mean || max, this one concatenates four statistics per channel:
# mean, max, mean of the top 4 and mean of the top 16 tokens. Everything else is the cascade's own: the same training
# script and settings (lowsep train.py: level 3, d 256, drop 0.1, wd 1e-4, 3000 steps, four tumour-fraction classes,
# ground truth), five out-of-fold copies for the train slides, the same rule (L6 >= 0.6, segment at p3 >= 0.5, paint
# at p_core >= 0.99, border following) and the same timed runner (rlcascade run_real_rl --model rule).
# The runs live under RLPOLICY_ROOT/pool4/runs so the cascade's own run folder never sees them.
#   python -m experiments.rlpolicy.pool4 train [lowsep train.py arguments]     e.g. --level 3 --ctx 0 --name _p4 --fold 2
#   python -m experiments.rlpolicy.pool4 oof                                   out-of-fold rule on the train slides (simulator)
#   python -m experiments.rlpolicy.pool4 time --out_dir DIR [--slides ...]     the timed rule on the test slides

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.lowsep import paths as P
from experiments.lowsep import train as T
from experiments.lowsep.model import ScreenHead
from experiments.rlpolicy import where as W

TAG = 'L3_noctx_p4_s0'
RUNS = f'{W.ROOT}/pool4/runs'


class ScreenHead4(ScreenHead):
    def __init__(self, tok_per_unit, ctx=True, d_in=256, d=256, p_drop=0.1):
        super().__init__(tok_per_unit, ctx, d_in, d, p_drop)
        self.mix = nn.Conv2d(4 * d, d, 1)

    def pool(self, h):
        """(B, C, H*k, W*k) -> (B, 4C, H, W): per unit and channel the mean, max, top-4 mean and top-16 mean."""
        B, C, H, W = h.shape
        k = self.k
        out = []
        for r0 in range(0, H // k, 32):          # unit rows in chunks, so a whole slide fits beside the token map
            x = h[:, :, r0 * k:(r0 + 32) * k]
            x = x.reshape(B, C, x.shape[2] // k, k, W // k, k).permute(0, 1, 2, 4, 3, 5).flatten(4)
            top = x.topk(min(16, k * k), -1)[0]
            out.append(torch.cat([x.mean(-1), top[..., 0], top[..., :4].mean(-1), top.mean(-1)], 1))
        return torch.cat(out, 2)

    def forward(self, tok):
        h = F.gelu(self.proj(tok))
        if self.ctx:
            h = F.gelu(h + self.tok_ctx(h))
        u = F.gelu(self.mix(self.pool(h)))
        if self.ctx:
            u = F.gelu(u + self.unit_ctx(u))
        u = F.gelu(self.hidden(u))
        return self.cls(self.drop(u))


def patch():
    """Train mode only: lowsep's trainer builds ScreenHead4 and writes to this study's own run folder."""
    P.run_dir = lambda tag: f'{RUNS}/{tag}'
    T.ScreenHead = ScreenHead4


def load4(tag, device):
    """cascade_prep.load_head for a four-statistic head, without touching how the cascade's other heads load."""
    args = json.load(open(f'{RUNS}/{tag}/args.json'))
    head = ScreenHead4(P.tokens_per_unit(args['level']), ctx=bool(args['ctx']), d=args.get('d', 256)).to(device).eval()
    head.load_state_dict(torch.load(f'{RUNS}/{tag}/best.pt', map_location=device)['model'])
    return head


def oof():
    from experiments.lowsep.maps import SlideMaps
    from experiments.rlpolicy import sim as S
    slides = S.load('train', None)
    heads = [load4(f'{TAG}_f{k}of5', 'cuda:0') for k in range(5)]
    base = [S.rule(s) for s in slides]
    tum = [i for i, s in enumerate(slides) if s.tumour]
    agree = []
    for s in slides:
        p = T.predict(heads[T.fold_of(s.name, 5)], SlideMaps(s.name, 3), 'cuda:0')[:, :s.hu, :s.wu].transpose(1, 2, 0).astype(np.float32)
        old = (s.tissue & (s.pg >= 0.6) & (s.p3 >= 0.5)).sum()
        s.p3, s.p_core = 1 - p[..., 0], np.where(p.argmax(-1) == 1, p[..., 1], 0.0).astype(np.float32)
        agree.append((old, (s.tissue & (s.pg >= 0.6) & (s.p3 >= 0.5)).sum()))
    fmt = lambda m: f"{m['sec']:.3f} s  Dice {m['dice']:.4f}  FROC {m['froc']:.4f}  L3 {m['l3']:.0f}  L2 {m['l2']:.0f}  paint {m['paint']:.1f}  FP {m['fp']:.2f}"
    print('cascade (mean || max head)      ', fmt(S.summarise(base)), flush=True)
    for tz in (0.3, 0.4, 0.5, 0.6, 0.7):
        cv = [S.rule(s, tz=tz) for s in slides]
        lost = sum(max(0, base[i]['found'] - cv[i]['found']) for i in tum)
        gained = sum(max(0, cv[i]['found'] - base[i]['found']) for i in tum)
        print(f'four-statistic head, p3 >= {tz}: {fmt(S.summarise(cv))}  lost {lost}  gained {gained}', flush=True)
    a = np.array(agree)
    print(f'units routed before border following at 0.5, mean per slide: cascade {a[:, 0].mean():.1f}, four-statistic head {a[:, 1].mean():.1f}', flush=True)
    print('done', flush=True)


def timed():
    from experiments.rlcascade import run_real_rl as RL
    from experiments.rlscreen import run_real as RR
    orig = RR.load_head
    RR.load_head = lambda tag, device: load4(TAG, device) if tag == 'L3_noctx_s0' else orig(tag, device)
    sys.argv = [sys.argv[0], '--model', 'rule'] + sys.argv[1:]
    RL.main()


if __name__ == '__main__':
    mode = sys.argv.pop(1)
    os.makedirs(RUNS, exist_ok=True)
    if mode == 'train':
        patch()
        T.main()
    elif mode == 'oof':
        oof()
    else:
        timed()
