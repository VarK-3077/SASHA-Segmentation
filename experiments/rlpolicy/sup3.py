# A supervised L3 router on the oracle's labels, no PPO stage: per L6-screened unit, classify leave / zoom / paint
# from the unit's level-3 tokens themselves instead of from any head's scores. Does a plain classifier on the
# embeddings reach what the PPO agent reaches from head outputs, or is the gap a training problem?
#   --arch mlp   pooled embedding: mean and max over the unit's 16 x 16 tokens (PCA-256), 512 numbers -> MLP
#   --arch pool  the supervised screen head's design: 1 x 1 projection of every token, optional 3 x 3 context,
#                mean || max over the unit's tokens, mix, hidden, classifier (lowsep ScreenHead for one unit)
# Labels: oracle.py's final route (default cascade_reward), on the units the supervised L6 screen keeps (pg >= 0.6).
# Cross-fitted like the agents: five models, each trained without one fold, play that fold's slides in the
# simulator (border tracing as in the cascade); a sixth on every train slide is the one test slides would get.
# Early stopping: one of the four training folds is held out as validation, the step with the lowest weighted
# validation loss is kept, and the model is refitted on all four folds for that many steps.
# The operating point is a threshold on 1 - p(leave): every threshold in THRS is played and saved as its own run
# (search/NAME/res.pkl, runs 'argmax', 't0.5', ...), in rl3's layout, so evalx scores them with the exact scorer.
# --prep cuts the token cache of the screened train units once (SUB/sup3_tok.npy, about 12 GB, float16).
# Usage: python -m experiments.rlpolicy.sup3 --prep
#        python -m experiments.rlpolicy.sup3 --out NAME --arch mlp|pool [training options]

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.rlpolicy import rl3
from experiments.rlpolicy import sim as S
from experiments.rlpolicy import where as W

CACHE = os.environ.get('SUP3_CACHE', '/dev/shm/venkatavks_sup3')
THRS = ('argmax', 0.5, 0.35, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02)
PAINTS = (0.5, 0.9, 0.99)      # second operating knob: how sure of "paint" before painting instead of segmenting
LEAVE, ZOOM, PAINT = 0, 1, 2


def screened(s):
    return (s.tissue & (s.pg >= 0.6))


def prep(split='train'):
    """Tokens of every L6-screened unit of the split's slides, one array in slide order (zeros where no tokens are cached)."""
    os.makedirs(CACHE, exist_ok=True)
    slides = S.load(split, 't1')
    n = sum(int(screened(s).sum()) for s in slides)
    out = np.lib.format.open_memmap(f'{CACHE}/{split}_tok.npy', 'w+', np.float16, (n, 256, 16, 16))
    index, at, missing = [], 0, 0
    for i, s in enumerate(slides):
        rr, cc = np.nonzero(screened(s))
        rc = np.load(f'{W.TOK3}/{s.name}_rc.npy')
        tok = np.load(f'{W.TOK3}/{s.name}.npy', mmap_mode='r')
        row = -np.ones((s.hu + 1, s.wu + 1), np.int64)
        ok = (rc[:, 0] < s.hu) & (rc[:, 1] < s.wu)
        row[rc[ok, 0], rc[ok, 1]] = np.flatnonzero(ok)
        rows = row[rr, cc]
        have = rows >= 0
        missing += int((~have).sum())
        if have.any():
            order = np.argsort(rows[have])
            block = np.asarray(tok[np.sort(rows[have])])
            dst = at + np.flatnonzero(have)[order]
            out[dst] = block
        index.append((s.name, at, len(rr)))
        at += len(rr)
        if (i + 1) % 40 == 0:
            print(i + 1, s.name, at, flush=True)
    out.flush()
    json.dump(dict(index=index, missing=missing), open(f'{CACHE}/{split}_index.json', 'w'))
    print(f'{split}: {n} screened units of {len(slides)} slides, {missing} without cached tokens', flush=True)


class EmbMLP(nn.Module):
    """Pooled embedding (mean || max over tokens, standardised, optionally the first k PCA dims of each) -> MLP."""

    def __init__(self, d_in, h=256, depth=2, p_drop=0.3, p_in=0.0):
        super().__init__()
        layers, d = [nn.Dropout(p_in)], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(p_drop)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 3))

    def forward(self, x):
        return self.net(x)


class PoolHead(nn.Module):
    """The screen head's design for one unit: project every token, optional context, mean || max, mix, hidden, classify."""

    def __init__(self, d_in=256, d=128, ctx=0, p_drop=0.2):
        super().__init__()
        self.proj = nn.Conv2d(d_in, d, 1)
        self.ctx = nn.Conv2d(d, d, 3, padding=1) if ctx else None
        self.mix = nn.Linear(2 * d, d)
        self.hidden = nn.Linear(d, d)
        self.drop = nn.Dropout(p_drop)
        self.cls = nn.Linear(d, 3)

    def forward(self, x):
        h = F.gelu(self.proj(x))
        if self.ctx is not None:
            h = F.gelu(h + self.ctx(h))
        u = F.gelu(self.mix(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)))
        return self.cls(self.drop(F.gelu(self.hidden(u))))


def build(a, d_in):
    return EmbMLP(d_in, a.h, a.depth, a.drop, a.in_drop) if a.arch == 'mlp' else PoolHead(256, a.h, a.ctx, a.drop)


def augment(x, a, g):
    """Train-time input changes. mlp: Gaussian noise on the standardised features. pool: a random flip / 90-degree
    rotation of the unit's token grid and dropped tokens (whole token vectors set to zero)."""
    if a.arch == 'mlp':
        if a.noise > 0:
            x = x + a.noise * torch.randn(x.shape, generator=g, device=x.device)
        return x
    if a.flip:
        k = int(torch.randint(4, (1,), generator=g, device=x.device))
        x = torch.rot90(x, k, (2, 3))
        if int(torch.randint(2, (1,), generator=g, device=x.device)):
            x = x.flip(3)
    if a.tok_drop > 0:
        keep = (torch.rand(x.shape[0], 1, 16, 16, generator=g, device=x.device) >= a.tok_drop).to(x.dtype)
        x = x * keep
    if a.noise > 0:
        x = x + a.noise * torch.randn(x.shape, generator=g, device=x.device)
    return x


def batch_x(X, idx, a):
    x = X[idx]
    return x.float() if a.arch == 'pool' else x


def loss_of(net, x, y, w, a, g=None, train=False):
    if train and a.mixup > 0:
        lam = float(np.random.default_rng(int(torch.randint(2 ** 31, (1,), generator=g, device=x.device))).beta(a.mixup, a.mixup))
        perm = torch.randperm(len(x), generator=g, device=x.device)
        out = net(lam * x + (1 - lam) * x[perm])
        return lam * F.cross_entropy(out, y, weight=w, label_smoothing=a.ls) + (1 - lam) * F.cross_entropy(out, y[perm], weight=w, label_smoothing=a.ls)
    return F.cross_entropy(net(x), y, weight=w, label_smoothing=a.ls if train else 0.0)


@torch.no_grad()
def predict(net, X, rows, a):
    net.eval()
    out = []
    for i in range(0, len(rows), 4096):
        out.append(torch.softmax(net(batch_x(X, rows[i:i + 4096], a)), 1))
    return torch.cat(out) if out else torch.zeros(0, 3, device=X.device)


def fit(a, X, Y, tr, va, seed, steps=None):
    """Trains on rows tr. With va: evaluates the weighted loss on va every a.eval_every steps and returns
    (net at the best step, best step, curve). With steps: trains exactly that long, no validation."""
    dev = X.device
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    net = build(a, X.shape[1]).to(dev)
    w = torch.tensor([1.0, a.cw, a.cw], device=dev)
    total = steps or a.steps
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05) if a.sched == 'cosine' else None
    best, best_step, best_sd, curve, bad = float('inf'), total, None, [], 0
    for step in range(1, total + 1):
        net.train()
        idx = tr[torch.randint(len(tr), (a.bs,), generator=g, device=dev)]
        x = augment(batch_x(X, idx, a), a, g)
        loss = loss_of(net, x, Y[idx], w, a, g, train=True)
        opt.zero_grad(); loss.backward(); opt.step()
        if sched is not None:
            sched.step()
        if va is not None and (step % a.eval_every == 0 or step == total):
            net.eval()
            with torch.no_grad():
                p = predict(net, X, va, a)
                vl = float(F.nll_loss(torch.log(p.clamp(min=1e-8)), Y[va], weight=w))
            curve.append((step, float(loss), vl))
            if vl < best - 1e-5:
                best, best_step, bad = vl, step, 0
                best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if a.patience and bad >= a.patience:
                    break
    if va is not None and best_sd is not None:
        net.load_state_dict(best_sd)
    return net, best_step, curve


def decide(p, thr, tp=0.5):
    """Class probabilities (n, 3) -> actions: act when 1 - p(leave) reaches thr (or plain argmax); an acting unit is
    painted when paint's share of the acting probability reaches tp (0.5 = the larger of the two), else segmented."""
    kind = np.where(p[:, 2] >= tp * (p[:, 1] + p[:, 2]), PAINT, ZOOM)
    if thr == 'argmax':
        return np.where(p.argmax(1) == LEAVE, LEAVE, kind)
    return np.where(1 - p[:, 0] >= thr, kind, LEAVE)


def play(s, p_scr, thr, tp=0.5):
    """A slide's route from the classifier's probabilities on its screened units (tissue order)."""
    m = s.tissue
    scr = screened(s)[m]
    a3 = np.zeros(int(m.sum()), np.int64)
    a3[scr] = decide(p_scr, thr, tp)
    return rl3.route(s, scr, a3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--arch', choices=('mlp', 'pool'), default='mlp')
    ap.add_argument('--oracle', default='cascade_reward')
    ap.add_argument('--h', type=int, default=256, help='hidden width (mlp) / token projection width (pool)')
    ap.add_argument('--depth', type=int, default=2, help='mlp: hidden layers (0 = a linear classifier)')
    ap.add_argument('--ctx', type=int, default=0, help='pool: 1 = a residual 3 x 3 conv over the token grid before pooling')
    ap.add_argument('--dims', type=int, default=256, help='mlp: keep the first k PCA dims of the mean and of the max')
    ap.add_argument('--drop', type=float, default=0.3)
    ap.add_argument('--in_drop', type=float, default=0.0, help='mlp: dropout on the input features')
    ap.add_argument('--noise', type=float, default=0.0, help='Gaussian input noise (mlp: in standard deviations of each feature)')
    ap.add_argument('--flip', type=int, default=1, help='pool: random flip / rot90 of the token grid')
    ap.add_argument('--tok_drop', type=float, default=0.0, help='pool: share of tokens zeroed')
    ap.add_argument('--mixup', type=float, default=0.0, help='Beta(alpha, alpha) mixup of inputs; 0 = off')
    ap.add_argument('--ls', type=float, default=0.0, help='label smoothing')
    ap.add_argument('--cw', type=float, default=10.0, help='weight of the zoom and paint classes')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--bs', type=int, default=1024)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--sched', choices=('cosine', 'flat'), default='flat', help='flat: constant lr, so an early-stopped step count can be refitted exactly')
    ap.add_argument('--eval_every', type=int, default=100)
    ap.add_argument('--patience', type=int, default=8, help='validation evaluations without improvement before stopping; 0 = run all steps, keep the best')
    ap.add_argument('--early', type=int, default=1, help='0 = no validation fold: train a.steps on the four folds')
    ap.add_argument('--keep', nargs='*', default=[], help="operating points whose played routes are saved in res.pkl (each costs about 3 MB; the others are only printed). 'all' keeps every one")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', type=int, default=1, help='ensemble: this many models (seeds seed .. seed + n - 1) per fold, probabilities averaged')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    if a.prep:
        prep('train')
        return
    t0 = time.time()
    slides = S.load('train', 't1')
    fold = W.folds()
    index = json.load(open(f'{CACHE}/train_index.json'))['index']
    assert [n for n, _, _ in index] == [s.name for s in slides]
    tok = np.load(f'{CACHE}/train_tok.npy', mmap_mode='r')
    dev = torch.device(a.device)
    if a.arch == 'pool':
        X = torch.from_numpy(np.ascontiguousarray(tok)).to(dev)                      # (N, 256, 16, 16) float16 on the GPU
    else:
        e = []
        for i in range(0, len(tok), 2048):
            t = torch.from_numpy(np.ascontiguousarray(tok[i:i + 2048])).to(dev).float().flatten(2)
            e.append(torch.cat([t.mean(2)[:, :a.dims], t.amax(2)[:, :a.dims]], 1))
        X = torch.cat(e)
        feat = dict(mu=X.mean(0).cpu(), sd=(X.std(0) + 1e-6).cpu(), dims=a.dims)     # kept for the timed runner
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)          # features are fixed (nothing trained), so one standardisation serves every fold
    Y, sid, k_of = [], [], []
    for i, s in enumerate(slides):
        scr_t, a3_t = rl3.oracle_actions(s, a.oracle)
        y = a3_t[scr_t > 0]
        assert len(y) == index[i][2]
        Y.append(y); sid.append(torch.full((len(y),), i)); k_of.append(torch.full((len(y),), fold[s.name]))
    Y, sid, k_of = torch.cat(Y).to(dev), torch.cat(sid).to(dev), torch.cat(k_of).to(dev)
    print(f'{len(Y)} screened units, labels leave/zoom/paint {torch.bincount(Y, minlength=3).tolist()}, {time.time() - t0:.0f} s to load', flush=True)
    rule = [S.rule(s) for s in slides]
    tum = [i for i, s in enumerate(slides) if s.tumour]
    probs = torch.zeros(len(Y), 3, device=dev)            # cross-fitted: every unit predicted by the model that did not see its slide
    probs_in = torch.zeros(len(Y), 3, device=dev)         # in-sample: predicted by the all-train model
    steps_used, info = [], []
    nets_all = []
    for e in range(a.seeds):
        sd0 = a.seed + 1000 * e
        steps_e = []
        for k in range(W.N_FOLDS):
            held = torch.nonzero(k_of == k)[:, 0]
            if a.early:
                v = (k + 1) % W.N_FOLDS
                tr = torch.nonzero((k_of != k) & (k_of != v))[:, 0]
                va = torch.nonzero(k_of == v)[:, 0]
                _, best, curve = fit(a, X, Y, tr, va, sd0 + 10 * (k + 1))
                best = max(best, a.eval_every)
                info.append(dict(seed=sd0, fold=k, best_step=best, curve=curve))
            else:
                best = a.steps
            net, _, _ = fit(a, X, Y, torch.nonzero(k_of != k)[:, 0], None, sd0 + 10 * (k + 1), steps=best)
            probs[held] += predict(net, X, held, a) / a.seeds
            steps_e.append(best)
            print(f'  seed {sd0} fold {k}: {best} steps' + (f", validation loss {min(c[2] for c in curve):.4f} at its best, {curve[-1][2]:.4f} at step {curve[-1][0]}; train loss {curve[-1][1]:.4f}" if a.early else ''), flush=True)
        steps_used += steps_e
        net, _, _ = fit(a, X, Y, torch.arange(len(Y), device=dev), None, sd0, steps=int(np.median(steps_e)))
        probs_in += predict(net, X, torch.arange(len(Y), device=dev), a) / a.seeds
        nets_all.append({n: v.detach().cpu() for n, v in net.state_dict().items()})
    w = torch.tensor([1.0, a.cw, a.cw], device=dev)
    ce = lambda p: float(F.nll_loss(torch.log(p.clamp(min=1e-8)), Y, weight=w))
    print(f'  weighted loss: in-sample {ce(probs_in):.4f}, cross-fitted {ce(probs):.4f}; accuracy on zoom+paint units in-sample '
          f'{float((probs_in.argmax(1) == Y)[Y > 0].float().mean()):.3f}, cross-fitted {float((probs.argmax(1) == Y)[Y > 0].float().mean()):.3f}', flush=True)
    P, PI = probs.cpu().numpy(), probs_in.cpu().numpy()
    fmt = lambda m: f"{m['sec']:.3f} s  Dice {m['dice']:.4f}  FROC {m['froc']:.4f}  L3 {m['l3']:.0f}  L2 {m['l2']:.0f}  paint {m['paint']:.1f}  FP {m['fp']:.2f}"
    print('rule            ', fmt(S.summarise(rule)), flush=True)
    out_dir = f'{W.ROOT}/search/{a.out}'
    os.makedirs(out_dir, exist_ok=True)
    res = dict(names=[s.name for s in slides], rule=rule, runs={}, args=vars(a), steps=steps_used, info=info)
    for thr, tp in [(t, q) for q in PAINTS for t in THRS]:
        cv = [play(s, P[at:at + n], thr, tp) for s, (_, at, n) in zip(slides, index)]
        ins = S.summarise([play(s, PI[at:at + n], thr, tp) for s, (_, at, n) in zip(slides, index)])
        key = (thr if thr == 'argmax' else f't{thr}') + ('' if tp == 0.5 else f'_p{tp}')
        print(f'{key}: cross-fitted {fmt(S.summarise(cv))}  lost {sum(max(0, rule[i]["found"] - cv[i]["found"]) for i in tum)}  gained '
              f'{sum(max(0, cv[i]["found"] - rule[i]["found"]) for i in tum)}  | in-sample Dice {ins["dice"]:.4f}  FROC {ins["froc"]:.4f}  L2 {ins["l2"]:.0f}', flush=True)
        if key in a.keep or 'all' in a.keep:
            res['runs'][key] = dict(cv=cv, nets=None, state=f'supervised {a.arch} on tokens, threshold {thr}', tok6=None, seg3=None)
    res['feat'] = feat if a.arch == 'mlp' else None
    res['P'], res['PI'] = P.astype(np.float16), PI.astype(np.float16)      # cross-fitted / in-sample probabilities: any point can be replayed
    res['nets_all'] = nets_all        # the all-train models (one per ensemble member): what test slides would get
    pickle.dump(res, open(f'{out_dir}/res.pkl', 'wb'))
    print(f'done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
