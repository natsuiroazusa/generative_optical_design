"""Sequence generator: a diffusion model over lens token rows (lens.tokens) of any element count.

Phase 1 (this file): the structure of a lens (how many elements, which are cemented, where the stop is) is given, and the
model generates the numbers: curvatures, thicknesses, spacings and glass (nd, vd, dPgF; snapped to the allowed catalogue
when decoded). That mirrors the current generator, which is also told the layout. Learning the structure too (phase 2)
is open; see docs/TRANSFORMER.md.

Conditioning (lookjob11): the spec (focal length, f-number, half field, back-focus group) and, optionally, quality numbers
Q of the design (QNAMES; measured under the bar in force, see quality()). Every quality number can be given or left out
on its own: training drops all of them for 15% of rows and each one for another 15%, so sampling can ask for any subset
("good MTF and cheap glass", or nothing). Classifier-free guidance > 1 pushes harder toward what was asked.

Model: every token gets its noisy numbers, its kind (element / stop) and cement flag, and a learned position embedding;
the spec, the quality numbers with their given/missing mask, and the diffusion time are embedded once and added to every
token. A pre-norm transformer encoder lets every token attend to every other (padding masked), and a linear head
predicts the noise on each token's numbers. Training: epsilon prediction with a cosine schedule; sampling: DDIM.
Fields that do not exist for a token (curvatures, thickness and glass of the stop; the spacing after the last token; the
spacing after a cemented element) are excluded from the loss and held at zero."""
import math, numpy as np, torch, torch.nn as nn
from lens import tokens as TK, glass as TG

CONT0 = ('c_front', 'c_back', 'thick', 'space', 'nd', 'vd', 'dpgf')   # the numbers the model generates
# Round B: LJ_ASPH=1 (set before import) adds the four asphere fields (tokens.ASPH_FIELDS) as generated numbers. Older
# networks are widened on load (seqgen15.load_net: zero weights for the new fields), and an asphere field is 0 in normalised
# units exactly when the surface is spherical (its mean is held at 0), so a widened network gives the same numbers.
ASPH = __import__('os').environ.get('LJ_ASPH', '0') == '1'
CONT = CONT0 + (TK.ASPH_FIELDS if ASPH else ()); NC0 = len(CONT0); ASPH_I = list(range(NC0, len(CONT)))
CI = [TK.K[f] for f in CONT]; NC = len(CONT); L_MAX = 12; NS = 6
ASPH_SD = 1.0         # spread of the asphere fields for a widened network (X units; refit by Norm on a bank with aspheres)
# Quality numbers (<= 0 means within the look-level limit of the bar, except steep and cost):
#   mtf   -log(min MTF figure / look floor)          lat   log(max lateral colour / look limit)
#   ax    log(axial colour blur um / look limit)     dist  log(|distortion| / look limit)
#   steep (max inner-element steepness - 0.60) / 0.12, so 1 = the hard limit 0.72
#   thick log(thickest element / 0.15 f)             cost  log(glass cost / (f / 50 mm)^3)
#   look0-2  the three look descriptors (asinh-scaled as the lookjob4-10 generators)
QNAMES = ('mtf', 'lat', 'ax', 'dist', 'steep', 'thick', 'cost', 'look0', 'look1', 'look2'); NQ = len(QNAMES); QI = {q: i for i, q in enumerate(QNAMES)}
# lookjob16: bars with q_aberr append the 16 signed aberration numbers (lens.aberr.NAMES, here 'ab_<name>') after these.
# Networks and quality normalisers carry their own width; QI_ALL names every column.
from lens import aberr as _AB
# lookjob17: + 14 field-curve numbers (a post-pass over the bank, lens/aberr.py)
QNAMES_ALL = QNAMES + tuple('ab_' + a for a in _AB.NAMES) + tuple('fc_' + a for a in _AB.FC_NAMES); QI_ALL = {q: i for i, q in enumerate(QNAMES_ALL)}
QI_ALL['len'] = len(QNAMES_ALL)   # tune17: length index column after the field curves (train17 LJ_TUNE_LEN=1)
# next bank (train17 LJ_COL=1): log(value / limit) of colour spherical, axial colour, violet and centre contrast (labels of the bank, not included), 0 = at the limit
QNAMES_COL = ('col_sph', 'col_ax', 'col_vio', 'col_ctr'); QI_ALL.update({q: len(QNAMES_ALL) + 1 + i for i, q in enumerate(QNAMES_COL)})
LOOK_MID = np.array([-2.6913e-04, -1.9358e-01, -3.0e-03]); LOOK_HALF = np.array([1.66309e-03, 3.1022607e-01, 6.597718e-02])
# asked for at sampling when "good" is wanted (raw units): MTF 1.35x the look floors, colour and distortion at 60% of the
# look limits, inner steepness <= 0.54, thickest <= 0.12 f. Cost and look are left to the caller.
QGOOD = dict(mtf=-0.3, lat=math.log(0.6), ax=math.log(0.6), dist=math.log(0.6), steep=-0.5, thick=math.log(0.8))


def _np(t): return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def field_mask(tok):
    """(B, L, NC) bool: which numbers exist for each token (see module docstring)."""
    tok = np.asarray(tok); kind = tok[..., TK.K['kind']]; elem = kind == TK.ELEM
    real = kind != TK.PAD; last = np.zeros_like(real)
    n = real.sum(1); last[np.arange(len(tok)), n - 1] = True
    m = np.zeros(tok.shape[:2] + (NC,), bool)
    after_cem = np.zeros_like(elem); after_cem[:, 1:] = elem[:, :-1] & (tok[:, :-1, TK.K['cem']] > 0.5)
    for j, f in enumerate(CONT):
        if f == 'space': m[..., j] = real & ~last & ~(elem & (tok[..., TK.K['cem']] > 0.5))
        elif f in ('a4f', 'a6f'): m[..., j] = elem & ~after_cem          # a cemented joint's asphere is on the back of the element in front
        else: m[..., j] = elem
    return m


def spec_features(S):
    """(B, 6): log focal length, f-number, half field (deg / 30), back-focus group one-hot (3)."""
    S = np.asarray(S, float); g = np.zeros((len(S), 3))
    lo = S[:, 3] if S.shape[1] >= 5 else np.full(len(S), 15.0)
    g[np.arange(len(S)), np.clip(np.searchsorted([25.0, 38.0], lo, side='right'), 0, 2)] = 1
    return np.concatenate([np.log(S[:, :1] / 50.0), S[:, 1:2] / 4.0, S[:, 2:3] / 30.0, g], 1)


def quality(F, C, o, S):
    """(B, NQ) quality numbers of evaluated designs: F the model module (lens.models.get(N)), C its criteria module,
    o = F.evaluate(...) under the bar in force, S the specs. Non-finite values are clipped to the bad end."""
    B = F.BAR; lv = C.level(C.FLOOR_LOOK); f = np.asarray(S, float)[:, 0]; n = len(f)
    r = _np(F.mtf_score(o)) / (_np(F.mtf_floors(o, C.FLOOR_LOOK)) if B.get('cells') else _np(C.FLOOR_LOOK))   # lj17: per-lens floors
    if B.get('field9'): r = np.concatenate([r, _np(F.mtf9_score(o)) / _np(F.mtf9_floors(o, C.FLOOR_LOOK))], 1)   # lj17: the 0.9 field
    if B.get('mtf20'): r = np.concatenate([r, _np(F.mtf20_values(o)) / B['mtf20']['look']], 1)        # lj17: 20 lp/mm alone
    r = np.nan_to_num(r, nan=0.0).min(1)
    lat = np.nan_to_num(_np(o['lat_colour_um']), nan=1e3, posinf=1e3).max(1)
    ax = np.nan_to_num(_np(o['axial_colour_um']), nan=1e4, posinf=1e4); axl = B['ax_um'][lv] if B.get('ax_um') else 120.0
    dist = np.abs(np.nan_to_num(_np(o['desc'][:, 5]), nan=1.0, posinf=1.0))
    st = np.nan_to_num(_np(o['steep_el'])[:, 1:-1].max(1), nan=2.0) if 'steep_el' in o and o['steep_el'].shape[1] > 2 else np.zeros(n)
    th = np.nan_to_num(_np(o['thick_el'].max(1).values), nan=1.0)
    if B.get('q_tix') and 'tix' in o: th = 0.15 * np.exp(np.nan_to_num(_np(o['tix']), nan=2.0, posinf=2.0))   # lookjob16: 'thick' column = thickness index (log)
    cost = np.nan_to_num(_np(o['cost']), nan=1e6) / (f / 50.0) ** 3
    look = np.arcsinh((np.nan_to_num(_np(o['desc'][:, C.LOOK_IDX]), nan=0.0) - LOOK_MID) / LOOK_HALF)
    ls, ds = (_np(t) for t in F.colour_dist_scale(o)) if B.get('cells') else (1.0, 1.0)   # lj17: wide cells' colour / distortion limits
    q = np.stack([-np.log(np.clip(r, 0.02, None)), np.log(np.clip(lat, 1e-2, None) / (B['lat'][lv] * ls)), np.log(np.clip(ax, 1e-1, None) / axl),
                  np.log(np.clip(dist, 1e-5, None) / (B['dist'][lv] * ds)), (st - 0.60) / 0.12, np.log(np.clip(th, 1e-3, None) / 0.15),
                  np.log(np.clip(cost, 1e-3, None))], 1)
    out = np.concatenate([np.clip(q, -8.0, 8.0), np.clip(look, -8.0, 8.0)], 1)
    if B.get('q_aberr'): out = np.concatenate([out, np.clip(_np(o['aberr']), -8.0, 8.0)], 1)   # NaN (rays failed) stays NaN: not given
    return out


class Norm:
    """Per-field mean and spread over the tokens where the field exists."""
    def __init__(self, tok=None, d=None):
        if d is not None: self.mu, self.sd = np.asarray(d['mu']), np.asarray(d['sd']); return
        tok = TK.widen(tok) if ASPH else np.asarray(tok); x = tok[..., CI]; m = field_mask(tok)
        self.mu = np.array([x[..., j][m[..., j]].mean() for j in range(NC)])
        self.sd = np.array([x[..., j][m[..., j]].std() + 1e-6 for j in range(NC)])
        for j in ASPH_I:                                                # spherical = 0: mean 0, spread over the aspheric surfaces only
            v = x[..., j][m[..., j] & (x[..., j] != 0)]; self.mu[j] = 0.0; self.sd[j] = (np.sqrt((v * v).mean()) if len(v) else ASPH_SD) + 1e-9
    def fwd(self, x): return (x - self.mu) / self.sd
    def inv(self, z): return z * self.sd + self.mu
    def state(self): return dict(mu=self.mu, sd=self.sd)


class QNorm:
    """Per-quality-number mean and spread over a bank (rows with the number finite)."""
    def __init__(self, Q=None, d=None):
        if d is not None: self.mu, self.sd = np.asarray(d['mu']), np.asarray(d['sd']); return
        Q = np.asarray(Q, float); self.mu = np.nanmean(Q, 0); self.sd = np.nanstd(Q, 0) + 1e-3
    def fwd(self, q): return (np.asarray(q, float) - self.mu) / self.sd
    def state(self): return dict(mu=self.mu, sd=self.sd)


def ask(n, qn, want=None, cost_sd=None):
    """(q, mask) for sampling n designs: `want` maps quality names to raw values (default QGOOD); `cost_sd` asks for glass
    cost that many bank standard deviations below the bank mean (None: cost left out)."""
    nq = len(qn.mu) if qn is not None else NQ                                         # lookjob16: the normaliser's width (10, or 26 with aberrations)
    want = dict(QGOOD if want is None else want); q = np.zeros((n, nq)); m = np.zeros((n, nq), bool)
    for k, v in want.items():
        v = np.broadcast_to(np.asarray(v, float), (n,)); q[:, QI_ALL[k]] = v; m[:, QI_ALL[k]] = np.isfinite(v)
    if cost_sd is not None: q[:, QI['cost']] = qn.mu[QI['cost']] - cost_sd * qn.sd[QI['cost']]; m[:, QI['cost']] = True
    return np.where(m, qn.fwd(q), 0.0), m


def time_embed(t, dim=64):
    h = dim // 2; f = torch.exp(-math.log(10000.0) * torch.arange(h, dtype=t.dtype) / h)
    a = t[:, None] * 1000.0 * f[None]; return torch.cat([torch.sin(a), torch.cos(a)], 1)


class TokenDenoiser(nn.Module):
    def __init__(self, width=128, layers=4, heads=4):
        super().__init__(); self.cfg = dict(width=width, layers=layers, heads=heads)
        self.inp = nn.Linear(NC + 3 + 1, width); self.pos = nn.Embedding(L_MAX, width)
        self.cond = nn.Sequential(nn.Linear(NS + 2 * NQ + 64, width), nn.SiLU(), nn.Linear(width, width))
        enc = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, NC))

    def forward(self, z, kind, cem, spec, q, qm, t, real):
        """z (B, L, NC) noisy normalised numbers; kind (B, L) long; cem (B, L); spec (B, NS); q (B, NQ) normalised
        quality numbers (0 where not given); qm (B, NQ) 1 where given; t (B,) in [0, 1]; real (B, L) bool.
        Returns the predicted noise (B, L, NC)."""
        k = nn.functional.one_hot(kind.long(), 3).to(z.dtype)
        h = self.inp(torch.cat([z, k, cem[..., None].to(z.dtype)], -1)) + self.pos(torch.arange(z.shape[1], device=z.device))[None].to(z.dtype)
        h = h + self.cond(torch.cat([spec, q * qm, qm, time_embed(t)], 1).to(z.dtype))[:, None]
        return self.out(self.enc(h, src_key_padding_mask=~real))


def nparams(net): return sum(p.numel() for p in net.parameters())


def alpha_bar(t): return torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2


def prep(tok, S, norm, Q=None, qn=None, dtype=torch.float32):
    """Training tensors (on torch's default device) for token rows tok (B, L, NF), specs S (B, 5), quality Q (B, NQ)."""
    tok = np.asarray(tok, float); m = field_mask(tok); kind = tok[..., TK.K['kind']]
    q = np.zeros((len(tok), NQ)) if Q is None else qn.fwd(Q); qm = np.zeros((len(tok), NQ), bool) if Q is None else np.isfinite(q)
    return dict(x0=torch.tensor(np.where(m, norm.fwd(tok[..., CI]), 0.0), dtype=dtype), m=torch.tensor(m), kind=torch.tensor(kind, dtype=torch.int8),
                cem=torch.tensor(tok[..., TK.K['cem']] > 0.5), spec=torch.tensor(spec_features(S), dtype=dtype),
                q=torch.tensor(np.nan_to_num(q), dtype=dtype), qm=torch.tensor(qm))


def loss_on(net, D, i, gen=None, p_all=0.15, p_each=0.15):
    """Diffusion loss on rows i of the prepared tensors D, with random dropping of the quality numbers."""
    x0, m = D['x0'][i], D['m'][i]; B = len(x0); dev = x0.device
    t = torch.rand(B, generator=gen, device=dev, dtype=x0.dtype) * 0.999 + 0.001
    ab = alpha_bar(t)[:, None, None]; eps = torch.randn(x0.shape, generator=gen, device=dev, dtype=x0.dtype) * m
    zt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    keep = (torch.rand(B, 1, generator=gen, device=dev) >= p_all) & (torch.rand(B, NQ, generator=gen, device=dev) >= p_each)
    qm = (D['qm'][i] & keep).to(x0.dtype); kind = D['kind'][i].long()
    pred = net(zt, kind, D['cem'][i].to(x0.dtype), D['spec'][i], D['q'][i], qm, t, kind != TK.PAD)
    return (((pred - eps) * m) ** 2).sum() / m.sum()


@torch.no_grad()
def sample(net, norm, struct_tok, S, q=None, qm=None, steps=50, guidance=1.0, seed=0, dtype=torch.float32, clip=5.0, init_tok=None, t0=None, groups=None):
    """New numbers for given structures: struct_tok (B, L, NF) supplies kind and cem per token (its numbers are ignored),
    S the specs, q / qm the normalised quality numbers asked for and their mask (see ask(); None = nothing asked).
    guidance > 1: classifier-free guidance toward what was asked. Returns token rows with generated numbers and
    glass = -1 (from_tokens snaps nd, vd, dpgf to the allowed catalogue). clip: each step's estimate of the clean numbers
    is held within +-clip (normalised units; the data sit within about +-4) and the noise re-derived from it, as usual for
    DDIM: near t = 1 the estimate divides by a tiny sqrt(alpha_bar), and small noise errors would otherwise run away.
    init_tok, t0 (re-noising): start from the lenses in init_tok (token rows, same structures) noised to time t0 in (0, 1)
    instead of from pure noise, and denoise from there with steps * t0 steps: t0 small keeps a lens close to the one
    given, t0 near 1 forgets it.
    groups (separate guidance): a list of (quality names, weight). The noise estimate becomes the unconditional one plus,
    for each group, weight x (estimate with only that group's numbers asked - unconditional): each group of quality
    numbers pulls with its own strength (e.g. optical quality and build quality apart). Overrides `guidance`."""
    st = np.asarray(struct_tok, float); B, L = st.shape[:2]; dev = next(net.parameters()).device
    g = torch.Generator(device=dev).manual_seed(seed)
    m = torch.tensor(field_mask(st), device=dev); kind = torch.tensor(st[..., TK.K['kind']], device=dev).long()
    cem = torch.tensor(st[..., TK.K['cem']], device=dev, dtype=dtype); real = kind != TK.PAD
    spec = torch.tensor(spec_features(S), device=dev, dtype=dtype)
    qt = torch.zeros(B, NQ, device=dev, dtype=dtype) if q is None else torch.tensor(q, device=dev, dtype=dtype)
    qmt = torch.zeros(B, NQ, device=dev, dtype=dtype) if qm is None else torch.tensor(qm, device=dev, dtype=dtype)
    z = torch.randn(B, L, NC, generator=g, device=dev, dtype=dtype) * m; ts = torch.linspace(0.999, 0.001, steps + 1, dtype=dtype, device=dev)
    if init_tok is not None:
        x_init = torch.tensor(np.where(m.cpu().numpy(), norm.fwd(np.asarray(init_tok, float)[..., CI]), 0.0), device=dev, dtype=dtype)
        a0 = alpha_bar(torch.tensor(float(t0), dtype=dtype, device=dev)); z = (a0.sqrt() * x_init + (1 - a0).sqrt() * z) * m
        ts = torch.linspace(float(t0), 0.001, max(2, int(round(steps * float(t0)))) + 1, dtype=dtype, device=dev)
    for a, b in zip(ts[:-1], ts[1:]):
        aa, ab_ = alpha_bar(a), alpha_bar(b); tt = torch.full((B,), float(a), device=dev, dtype=dtype)
        if groups is not None:
            e0 = net(z, kind, cem, spec, torch.zeros_like(qt), torch.zeros_like(qmt), tt, real); eps = e0.clone()
            for names_, w_ in groups:
                gm = torch.zeros_like(qmt); gm[:, [QI[k] for k in names_]] = 1.0; gm = gm * qmt
                eps = eps + w_ * (net(z, kind, cem, spec, qt * gm, gm, tt, real) - e0)
        else: eps = net(z, kind, cem, spec, qt, qmt, tt, real)
        if groups is None and guidance != 1.0 and qm is not None:
            e0 = net(z, kind, cem, spec, torch.zeros_like(qt), torch.zeros_like(qmt), tt, real); eps = e0 + guidance * (eps - e0)
        eps = eps * m; x0 = (z - (1 - aa).sqrt() * eps) / aa.sqrt()
        if clip: x0 = x0.clamp(-clip, clip); eps = (z - aa.sqrt() * x0) / (1 - aa).sqrt()
        z = (ab_.sqrt() * x0 + (1 - ab_).sqrt() * eps) * m
    out = st.copy(); vals = np.where(m.cpu().numpy(), norm.inv(z.float().cpu().numpy()), 0.0)
    out[..., CI] = vals; out[..., TK.K['glass']] = np.where(kind.cpu().numpy() == TK.ELEM, -1, 0)
    return out


class SeqGen:
    """Small in-memory wrapper (tests, CPU pilots): token rows (B, L, NF), specs (B, 5), optional quality (B, NQ)."""
    def __init__(self, tok, S, Q=None, width=128, layers=4, heads=4, lr=3e-4, seed=0):
        torch.manual_seed(seed); self.norm = Norm(tok); self.qn = QNorm(Q) if Q is not None else None
        self.net = TokenDenoiser(width, layers, heads).double()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.D = prep(tok, S, self.norm, Q, self.qn, dtype=torch.float64); self.n = len(tok)

    def step(self, batch=256, rng=None):
        rng = rng or np.random; i = torch.as_tensor(rng.randint(0, self.n, batch))
        loss = loss_on(self.net, self.D, i); self.opt.zero_grad(); loss.backward(); self.opt.step(); return float(loss.detach())

    def sample(self, struct_tok, S, steps=50, seed=0, want=None, guidance=1.0):
        q = qm = None
        if want is not None and self.qn is not None: q, qm = ask(len(struct_tok), self.qn, want)
        return sample(self.net, self.norm, struct_tok, S, q, qm, steps, guidance, seed, dtype=torch.float64)
