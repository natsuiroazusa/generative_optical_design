"""Generator for the free 6-element model (lookjob9): gen8 with 6 elements, back-focus groups, the lookjob9 criteria and
post-training penalties. Conditional diffusion over (geometry, glasses, layout), layout-balanced post-training with
optional row and layout weights (penalties), success predictor for best-of-N ranking.
Design vector Z (49): 25 geometry variables (normalised), 6 glasses as (nd, vd) (12), layout code (12: 5 cement bits as
+-1, stop position one-hot as +-1). Decoding snaps glasses to the catalogue and the layout to the nearest valid one.
Condition (157): spec (log f, log N) 2 + back-focus group one-hot 3 + look knobs (asinh-scaled) 3 + quality numbers 4
+ layout one-hot 144 + flag 1.
Quality numbers (<= 0 = meets the look-level limit, criteria of free6 bar 'lj9'): q0 = -log(min MTF figure / look floor),
q1 = log(max lateral colour / 20 um), q2 = log(thickest element / 0.15f) (the soft thickness target), q3 = log(|dist| / 2.5%).
Network: residual MLP (default 2560 wide, 6 blocks of 2560-8192-2560, ~259M parameters), bf16 on GPU, EMA weights.
Sampling: DDIM, 50 of the 200 training steps, eta 0."""
import os, time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from lens import glass as TG, model as F, criteria as C6, specs as PL
DEV = TG.DEV; N = F.N; NV = F.NV; NCODE = (N - 1) + (N + 1); D = NV + 2 * N + NCODE; NQ = 4; NG = PL.NGRP
NC = 2 + NG + C6.NL + NQ + F.NT + 1
LOOK_MID = np.array([-2.6913e-04, -1.9358e-01, -2.9998e-03]); LOOK_HALF = np.array([1.66309e-03, 3.1022607e-01, 6.597718e-02])  # as lookjob4-8
QT_GOOD = np.array([-0.3, -0.7, -0.2, -0.5])        # asked for at sampling: MTF 1.35x look floors, lateral <= 10 um, thickest <= 0.12f, |dist| <= 1.5%
GS = slice(2, 2 + NG); QS = slice(2 + NG + C6.NL, 2 + NG + C6.NL + NQ); TS = slice(2 + NG + C6.NL + NQ, NC)
def _np(t): return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
def qfeat(ms6, lat, thick_max, dist):
    fl = C6.FLOOR_LOOK.cpu().numpy(); r = np.nan_to_num(np.asarray(ms6, float) / fl, nan=0.0).min(1)
    q = [-np.log(np.clip(r, 0.02, None)), np.log(np.clip(np.nan_to_num(np.asarray(lat, float), nan=1e3).max(1), 1e-2, None) / 20.0),
         np.log(np.clip(np.nan_to_num(np.asarray(thick_max, float), nan=1.0), 1e-3, None) / 0.15), np.log(np.clip(np.abs(np.nan_to_num(np.asarray(dist, float), nan=1.0)), 1e-5, None) / 0.025)]
    return np.clip(np.stack(q, 1), -4.0, 4.0)
def qfeat_out(o): return qfeat(_np(F.mtf_score(o)), _np(o['lat_colour_um']), _np(o['thick_el'].max(1).values), _np(o['desc'][:, 5]))
def accept_out(o, floor):
    """Meets the current bar's criteria at this level (as core6, without the polish push)."""
    _, a = C6._parts(o, floor, None, None, None); return _np(a)
TOPO_CODE = np.array([[2 * c - 1 for c in cem] + [1 if p == k else -1 for k in range(N + 1)] for cem, p in F.TOPOS], float)
def enc(X, G, T, nm):
    return np.concatenate([(np.asarray(X, float) - nm['MU']) / nm['SD'], ((TG.NDVD[np.asarray(G)] - [1.65, 45.0]) / [0.15, 20.0]).reshape(len(G), 2 * N), TOPO_CODE[np.asarray(T)]], 1)
def dec(Z, nm, T=None):
    """Z -> (X, G, T). With T given, the layout is forced (X is canonicalised for it); otherwise the nearest valid layout code."""
    X = nm['MU'] + Z[:, :NV] * nm['SD']; nv = Z[:, NV:NV + 2 * N].reshape(-1, N, 2) * [0.15, 20.0] + [1.65, 45.0]
    G = TG.snap_glass(nv.reshape(-1, 2)).reshape(-1, N)
    if T is None: T = ((TOPO_CODE[None] - Z[:, NV + 2 * N:][:, None]) ** 2).sum(2).argmin(1)
    T = np.asarray(T); return F.canon(X, T), G, T
def cond(S, L, Q, T):
    """S: 5-column specs (the back-focus group is read from the window); T: layout ids, or -1 where the model chooses."""
    S = np.asarray(S, float); T = np.asarray(T); oh = np.zeros((len(S), F.NT)); g = T >= 0; oh[np.flatnonzero(g), T[g]] = 1
    gr = np.zeros((len(S), NG)); gr[np.arange(len(S)), PL.group_of_spec(S)] = 1
    return np.concatenate([np.stack([(np.log(S[:, 0]) - np.log(60)) / 0.6, (np.log(S[:, 1]) - np.log(4.5)) / 0.35], 1), 2 * gr - 1,
                           np.arcsinh((np.asarray(L, float) - LOOK_MID) / LOOK_HALF), np.asarray(Q, float) / 1.5, oh, g[:, None].astype(float)], 1)
def norm_from(X): return dict(MU=np.asarray(X, float).mean(0), SD=np.asarray(X, float).std(0) * 2 + 1e-3)
Tn = 200; beta = torch.linspace(1e-4, 0.02, Tn, dtype=torch.float32); alpha = 1 - beta; abar = torch.cumprod(alpha, 0)
def temb(t):
    fr = torch.exp(torch.linspace(0, 6, 16, dtype=torch.float32))[None] * t[:, None].float() / Tn; return torch.cat([torch.sin(fr), torch.cos(fr)], 1)
class Block(nn.Module):
    def __init__(s, w, inner):
        super().__init__(); s.ln = nn.LayerNorm(w); s.l1 = nn.Linear(w, inner); s.l2 = nn.Linear(inner, w)
        nn.init.zeros_(s.l2.weight); nn.init.zeros_(s.l2.bias)
    def forward(s, h, e): return h + s.l2(Fn.silu(s.l1(s.ln(h) + e)))
class Net(nn.Module):
    def __init__(s, width=2560, inner=8192, blocks=6):
        super().__init__(); s.cfg = dict(width=width, inner=inner, blocks=blocks)
        s.inp = nn.Linear(D, width); s.emb = nn.Sequential(nn.Linear(NC + 32, width), nn.SiLU(), nn.Linear(width, width))
        s.blocks = nn.ModuleList([Block(width, inner) for _ in range(blocks)]); s.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))
    def forward(s, x, c, t):
        e = s.emb(torch.cat([c, temb(t)], 1)); h = s.inp(x)
        for b in s.blocks: h = b(h, e)
        return s.out(h)
BIG = dict(width=2560, inner=8192, blocks=6)
def make_net(width=2560, inner=8192, blocks=6): return Net(width, inner, blocks).float()
def nparams(net): return sum(p.numel() for p in net.parameters())
def _ac(): return torch.autocast('cuda', dtype=torch.bfloat16) if DEV == 'cuda' else torch.autocast('cpu', enabled=False)
def _f32(a): return a if isinstance(a, torch.Tensor) else torch.tensor(np.asarray(a, np.float32), dtype=torch.float32)
def diffusion_loss(net, z0, c, drop_topo=0.0):
    if drop_topo: c = c.clone(); m = torch.rand(len(c)) < drop_topo; c[m, TS] = 0.0
    B = len(z0); t = torch.randint(0, Tn, (B,)); e = torch.randn(B, D, dtype=torch.float32)
    zt = abar[t].sqrt()[:, None] * z0 + (1 - abar[t]).sqrt()[:, None] * e
    with _ac(): pred = net(zt, c, t)
    return ((pred.float() - e) ** 2).mean()
class Trainer:
    """AdamW, bf16 autocast, grad clip 1, EMA. The net may be wrapped in DistributedDataParallel (pretraining);
    s.module is the bare model the EMA follows."""
    def __init__(s, net, lr=3e-4, ema=0.9995, wd=0.01):
        s.net = net; s.module = net.module if hasattr(net, 'module') else net
        s.ema = copy.deepcopy(s.module).eval(); [p.requires_grad_(False) for p in s.ema.parameters()]
        s.opt = torch.optim.AdamW(s.net.parameters(), lr, weight_decay=wd); s.lr = lr; s.decay = ema
    @torch.no_grad()
    def _ema(s):
        for pe, p in zip(s.ema.parameters(), s.module.parameters()): pe.lerp_(p, 1 - s.decay)
    def step(s, loss):
        s.opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(s.net.parameters(), 1.0); s.opt.step(); s._ema()
    def save(s, path): torch.save(dict(net=s.module.state_dict(), ema=s.ema.state_dict(), cfg=s.module.cfg), path + '.tmp'); os.replace(path + '.tmp', path)
@torch.no_grad()
def heldout_loss(net, Z, Cc, n=16384, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed); Z, Cc = _f32(Z[:n]), _f32(Cc[:n]); n = len(Z)
    t = torch.randint(0, Tn, (n,), generator=g); e = torch.randn(n, D, dtype=torch.float32, generator=g)
    zt = abar[t].sqrt()[:, None] * Z + (1 - abar[t]).sqrt()[:, None] * e
    with _ac(): pred = net(zt, Cc, t)
    return float(((pred.float() - e) ** 2).mean())
@torch.no_grad()
def sample_z(net, Cc, steps=50, bs=65536):
    """DDIM (eta 0) over `steps` of the Tn training steps; returns Z."""
    ts = np.linspace(Tn - 1, 0, steps).round().astype(int); out = []
    for i in range(0, len(Cc), bs):
        c = _f32(Cc[i:i + bs]); n = len(c); z = torch.randn(n, D, dtype=torch.float32)
        for k, t in enumerate(ts):
            with _ac(): e = net(z, c, torch.full((n,), int(t))).float()
            a_t = abar[t]; x0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
            a_p = abar[ts[k + 1]] if k + 1 < len(ts) else torch.tensor(1.0, dtype=torch.float32)
            z = a_p.sqrt() * x0 + (1 - a_p).sqrt() * e
        out.append(z.double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, D))
def sample(net, Cc, nm, T=None, steps=50): return dec(sample_z(net, Cc, steps), nm, T)
def evaluate_np(X, G, T, S, keys=('desc', 'mtf', 'cost', 'lat_colour_um', 'axial_colour_dof', 'diam_mm'), bs=32768, **kw):
    parts = {k: [] for k in keys}
    for i in range(0, len(X), bs):
        o = F.evaluate(X[i:i + bs], G[i:i + bs], T[i:i + bs], S[i:i + bs], **kw)
        for k in keys: parts[k].append(_np(F.mtf_score(o)) if k == 'mtf_score' else _np(o[k]))
    return {k: np.concatenate(v) for k, v in parts.items()}
# ---------------- post-training
def row_penalty(thick_max):
    """Post-training weight for a design's thickest element (f units): 1 up to 0.15f, then exp(-(excess / 0.05))."""
    return np.exp(-np.clip(np.nan_to_num(np.asarray(thick_max, float), nan=1.0) - 0.15, 0, None) / 0.05)
def layout_penalty(T): return 0.5 ** PL.JOINTS[np.asarray(T).astype(int)]
GLASS_P0, GLASS_TAU = 2.5, 1.5
def glass_price(G):
    """Mean catalogue price of a design's glasses (N-BK7 = 1; SK ~2.5, SF 1.8, BaF 3, LaK 5, LaF/LaSF 7)."""
    return TG.PRICE.cpu().numpy()[np.asarray(G).astype(int)].mean(1)
def glass_penalty(G):
    """lookjob10 reward term for glass: 1 up to a mean price of 2.5, then exp(-(excess / 1.5)) (mean 4 -> 0.37, 7 -> 0.05)."""
    return np.exp(-np.clip(glass_price(G) - GLASS_P0, 0, None) / GLASS_TAU)
def cell_id(S):
    """Spec cell index (focal length, f-number, back-focus group) of 5-column spec rows; -1 if not on the plan's grid."""
    S = np.asarray(S, float); fi = np.array([{f: i for i, f in enumerate(PL.FMM)}.get(int(round(x)), -1) for x in S[:, 0]])
    ni = np.argmin(np.abs(S[:, 1:2] - np.asarray(PL.FNO)[None]), 1); ok = (fi >= 0) & (np.abs(S[:, 1] - np.asarray(PL.FNO)[ni]) < 0.02)
    return np.where(ok, (fi * len(PL.FNO) + ni) * PL.NGRP + PL.group_of_spec(S), -1)
def graded_weight(S, G, lab, good=True):
    """lookjob10 graded reward: post-training row weights for confirmed designs (arm W).
    All rows: thickness penalty x glass-price penalty x size penalty, with each spec cell's total weight proportional to the
    square root of its row count (rare cells are not drowned out). Size penalty: length and largest diameter relative to the
    median of the design's own spec cell, exp(-(excess / 0.15)) and exp(-(excess / 0.25)).
    Good rows also: (MTF headroom capped to 1-1.5, / 1.15)^4 x (1 + lateral-colour margin) x (1 + distortion margin), the margins
    as fractions of the good limits. lab: dict with thick, headroom, lat (n, 2), dist, track, diam."""
    S = np.asarray(S, float); n = len(S); c = cell_id(S); B = F.BAR
    w = row_penalty(lab['thick']) * glass_penalty(G)
    tr = np.nan_to_num(np.asarray(lab['track'], float), nan=9.0); dm = np.nan_to_num(np.asarray(lab['diam'], float), nan=1e3)
    u, inv, cnt = np.unique(c, return_inverse=True, return_counts=True); mt = np.ones(len(u)); md = np.ones(len(u))
    for k in range(len(u)): m = inv == k; mt[k] = np.median(tr[m]); md[k] = np.median(dm[m])
    w = w * np.exp(-np.clip(tr / mt[inv] - 1, 0, None) / 0.15) * np.exp(-np.clip(dm / md[inv] - 1, 0, None) / 0.25)
    if good:
        hr = np.clip(np.nan_to_num(np.asarray(lab['headroom'], float), nan=1.0), 1.0, 1.5)
        mc = np.clip(1 - np.nan_to_num(np.asarray(lab['lat'], float), nan=99.0).max(1) / B['lat']['strict'], 0, 1)
        md_ = np.clip(1 - np.abs(np.nan_to_num(np.asarray(lab['dist'], float), nan=1.0)) / B['dist']['strict'], 0, 1)
        w = w * (hr / 1.15) ** 4 * (1 + mc) * (1 + md_)
    tot = np.bincount(inv, weights=w, minlength=len(u)); return w * (np.sqrt(cnt) / np.maximum(tot, 1e-300))[inv]
class Pool:
    """Training rows (Z, C) on the device, with layout ids for balanced draws: a layout is picked with probability
    proportional to (its row count)^temper x its layout weight, then a row of it with probability proportional to its
    row weight. Weights None = all 1 (lookjob8). Non-finite rows are dropped."""
    def __init__(s, Z, Cc, T, temper=0.5, row_w=None, layout_w=None):
        Z, Cc, T = np.asarray(Z, float), np.asarray(Cc, float), np.asarray(T).astype(int); ok = np.isfinite(Z).all(1) & np.isfinite(Cc).all(1)
        rw = np.ones(len(T)) if row_w is None else np.asarray(row_w, float); ok &= np.isfinite(rw) & (rw > 0)
        s.dropped = int((~ok).sum()); Z, Cc, T, rw = Z[ok], Cc[ok], T[ok], rw[ok]; o = np.argsort(T, kind='stable'); T, rw = T[o], rw[o]
        s.Z, s.C = _f32(Z[o]), _f32(Cc[o]); s.n = len(T)
        u, st, cnt = np.unique(T, return_index=True, return_counts=True); s.layouts = u
        lw = np.ones(len(u)) if layout_w is None else np.asarray(layout_w, float)[u]
        pr = (cnt.astype(float) ** temper) * lw if len(cnt) else np.ones(1)
        # row probability = layout probability x (row weight / sum of row weights in its layout)
        sums = np.add.reduceat(rw, st) if len(st) else np.ones(1); p_row = np.repeat(pr / pr.sum(), cnt) * rw / np.repeat(sums, cnt) if s.n else np.ones(0)
        s.p_row = torch.as_tensor(p_row / max(p_row.sum(), 1e-300), dtype=torch.float32); s.uniform = row_w is None and layout_w is None and temper == 0
    def draw(s, m, balanced=True):
        if not balanced: return torch.randint(0, s.n, (m,))
        return torch.multinomial(s.p_row, m, replacement=True)
def train_mix(TR, pools, shares, steps, batch=4096, drop_t=0.3, balanced=None, warmup=200, log=None):
    """pools: list of Pool (or None); shares: fraction of each batch from each pool (re-normalised over pools present).
    Learning rate: linear warm-up over `warmup` steps to the Trainer's lr, then constant."""
    balanced = balanced or [True] * len(pools)
    pp = [(p, sh, bl) for p, sh, bl in zip(pools, shares, balanced) if p is not None and p.n > 0]
    if not pp:
        if log: log('    no training data: post-training skipped')
        return None
    tot = sum(sh for _, sh, _ in pp); ns = [int(round(batch * sh / tot)) for _, sh, _ in pp]; ns[0] += batch - sum(ns); t0 = time.time(); run = None; skipped = 0
    for k in range(steps):
        for gp in TR.opt.param_groups: gp['lr'] = TR.lr * min(1.0, (k + 1) / max(warmup, 1))
        zs, cs = [], []
        for (p, _, bl), m in zip(pp, ns):
            i = p.draw(m, bl); zs.append(p.Z[i]); cs.append(p.C[i])
        loss = diffusion_loss(TR.net, torch.cat(zs), torch.cat(cs), drop_t)
        if not bool(torch.isfinite(loss)): skipped += 1; TR.opt.zero_grad(set_to_none=True); continue
        TR.step(loss)
        if (k + 1) % 200 == 0 or k == steps - 1:
            lv = float(loss.detach()); run = lv if run is None else 0.8 * run + 0.2 * lv
            if log and ((k + 1) % 2000 == 0 or k == steps - 1): log(f'    step {k+1}/{steps}: loss {run:.4f} ({time.time()-t0:.0f}s)' + (f', {skipped} non-finite steps skipped' if skipped else ''))
    return run
class Predictor(nn.Module):
    """P(good after polish), P(look-level or better after polish) from (start design Z, spec, back-focus group, layout)."""
    def __init__(s, h=512):
        super().__init__(); s.f = nn.Sequential(nn.Linear(D + 2 + NG + F.NT, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(s, x): return s.f(x)
def pred_features(Z, S, T):
    oh = np.zeros((len(T), F.NT)); oh[np.arange(len(T)), np.asarray(T).astype(int)] = 1
    gr = np.zeros((len(T), NG)); gr[np.arange(len(T)), PL.group_of_spec(S)] = 1
    return np.concatenate([np.asarray(Z, float), np.stack([(np.log(S[:, 0]) - np.log(60)) / 0.6, (np.log(S[:, 1]) - np.log(4.5)) / 0.35], 1), gr, oh], 1)
def _auc(s, y):
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    if y.sum() == 0 or (~y).sum() == 0: return float('nan')
    r = np.argsort(np.argsort(s)) + 1; return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
def train_predictor(Xf, yg, yl, steps=3000, batch=4096, log=None):
    """Weighted BCE (positives up-weighted); returns the model and its held-out AUC for 'good' and for 'look-level or better'."""
    P = Predictor().float(); opt = torch.optim.AdamW(P.parameters(), 1e-3, weight_decay=1e-4)
    n = len(Xf); perm = np.random.default_rng(0).permutation(n); nh = max(1, n // 10); ho, tr = perm[:nh], perm[nh:]
    ok = np.isfinite(Xf).all(1); X = _f32(np.nan_to_num(Xf)); Y = _f32(np.stack([yg, yl], 1).astype(np.float32)); tri = torch.as_tensor(tr[ok[tr]])
    pos = Y[tri].mean(0).clamp(min=1e-4); wpos = (1 - pos) / pos
    for k in range(steps):
        i = tri[torch.randint(0, len(tri), (min(batch, len(tri)),))]
        l = Fn.binary_cross_entropy_with_logits(P(X[i]), Y[i], pos_weight=wpos); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): s = torch.sigmoid(P(X[torch.as_tensor(ho)])).cpu().numpy()
    aucg, aucl = _auc(s[:, 0], np.asarray(yg)[ho]), _auc(s[:, 1], np.asarray(yl)[ho]); P.eval()
    if log: log(f'    predictor: {n:,} starts ({int(np.sum(yg)):,} good, {int(np.sum(yl)):,} look-level or better); held-out AUC good {aucg:.3f}, look-level {aucl:.3f}')
    return P, aucg, aucl
@torch.no_grad()
def predict(P, Xf, bs=262144):
    """Ranking score: P(good) + 0.2 P(look-level or better) (the look-level term breaks ties while good lenses are rare)."""
    out = []
    for i in range(0, len(Xf), bs):
        s = torch.sigmoid(P(_f32(np.nan_to_num(Xf[i:i + bs])))); out.append((s[:, 0] + 0.2 * s[:, 1]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)
