"""Sequence generator of lookjob15: lens.seqgen's token diffusion model with the four changes of the lookjob15 plan
(2026-12-16; trials T3, G2, G3 and the training benchmark on the B200):

1. The bar as an input. Every row carries pass bits under the bars it was judged by (BARS15: lj16 and lj16r; for each,
   valid / look-level / good, thermometer-coded, with a given/missing mask), next to the quality numbers Q. Sampling asks
   for "good under lj16" with split guidance (eps_none + w_bar (eps_bar - eps_none) + w_q (eps_bar,q - eps_bar), default
   w_bar 2, w_q 1): T3 +47% expected good per start over no bar, and plain guidance at w = 2 hurt every arm.
   mode 'additive' (one condition vector, as lens.seqgen) or 'prefix' (three tokens SPEC / BAR / QUAL in front of the
   lens tokens; +27% compute per step). T3 left the choice open: prefix + split 0.1309 vs additive w1 0.1132.
2. Infilling. Each training row is plain (every field generated) or one of six mask families (glass known, a span of 1-3
   tokens generated, the front or rear group known, curvatures generated, thicknesses and spaces generated, random
   fields); known fields are given clean or, for a quarter of the masked rows, at a lower noise level, through a
   per-field noise-level input (zero-initialised). G2: structure moves (span1) 334 vs 276 good of 512 (z 3.7).
3. Heads on the pooled hidden state: the polish outcome of a start (logit) and the quality numbers the network was not
   given. G2 arm D: polish AUC 0.815 against 0.737 for lookjob14's chance table.
4. A physics consistency loss on the clean estimate: Huber of the difference in third-order image errors of the
   predicted and true lens (lens.tokphys), on a quarter of the rows, weight 0.03, off for the first 10% of steps and
   ramped in by 20%. G3: fresh proposals 115 vs 73 good of 512 (z 3.4), held-out noise loss +2.9%.
The network body uses fused scaled-dot-product attention blocks (same size as lens.seqgen's 512 x 12 x 8, 38M
parameters plus the heads): 147k rows/s on one B200 with torch.compile and bf16 autocast, 3.7x lookjob12's step.

Everything is float32 on purpose: lens.glass sets float64 as torch's default dtype at import (for the tracer)."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from lens import seqgen as SG, tokens as TK, tokphys as TP

F32 = torch.float32
NC, NQ, CI, CONT, QNAMES, QI, QGOOD = SG.NC, SG.NQ, SG.CI, SG.CONT, SG.QNAMES, SG.QI, SG.QGOOD
L_MAX = SG.L_MAX; NPRE = 3; L_MAX17 = 18     # lookjob17 networks: 16 elements + stop + 1 spare
BARS15 = ('lj16', 'lj16r'); NB = 3 * len(BARS15)                 # bit 3b + k: under bar b, level >= k + 1 (valid, look, good)
NS15 = 7
GEO = [CONT.index(k) for k in ('c_front', 'c_back', 'thick', 'space')]; GLS = [CONT.index(k) for k in ('nd', 'vd', 'dpgf')]
CURV = GEO[:2]; SPC = GEO[2:]
MIX = dict(plain=0.50, glass=0.10, span=0.175, group=0.05, curv=0.05, spacing=0.05, random=0.075)   # infilling tasks (G2)
P_SOFT = 0.25
NOUT = 1 + NQ                                                    # heads: polish logit, quality numbers


def spec15(S):
    """(B, 7) spec features: log(f / 50), log2(N) / 3, (2 / N)^2 (light), half field / 30, back-focus group one-hot."""
    S = np.asarray(S, float); g = np.zeros((len(S), 3)); g[np.arange(len(S)), np.clip(np.searchsorted([25.0, 38.0], S[:, 3] + 1e-9), 0, 2)] = 1
    return np.concatenate([np.log(S[:, :1] / 50), np.log2(S[:, 1:2]) / 3, (2 / S[:, 1:2]) ** 2, S[:, 2:3] / 30, g], 1)


def bits(n, levels):
    """Bar bits (n, NB) and mask: levels maps a bar name of BARS15 to (valid, look, good) arrays (or None = not judged;
    a single None inside means that level was not judged)."""
    v = np.zeros((n, NB), np.uint8); m = np.zeros((n, NB), bool)
    for bar, lv in (levels or {}).items():
        if lv is None: continue
        b = BARS15.index(bar)
        for k, x in enumerate(lv):
            if x is None: continue
            v[:, 3 * b + k] = np.broadcast_to(np.asarray(x, bool), (n,)); m[:, 3 * b + k] = True
    return v, m


def ask_bits(n, bar='lj16', level=3):
    """Bits asking for `level` (1 valid, 2 look, 3 good) under `bar`, other bars left out."""
    lv = [None, None, None]
    for k in range(3): lv[k] = np.full(n, k < level)
    return bits(n, {bar: lv})


class Block(nn.Module):
    def __init__(s, w, h):
        super().__init__(); s.h = h; s.n1 = nn.LayerNorm(w); s.qkv = nn.Linear(w, 3 * w); s.o = nn.Linear(w, w); s.n2 = nn.LayerNorm(w)
        s.f1 = nn.Linear(w, 4 * w); s.f2 = nn.Linear(4 * w, w)

    def forward(s, x, bias):
        B, T, W = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, W // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.o(Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, T, W))
        return x + s.f2(Fn.gelu(s.f1(s.n2(x)), approximate='tanh'))


def time_embed(t, dim=64):
    h = dim // 2; f = torch.exp(-math.log(10000.0) * torch.arange(h, dtype=t.dtype, device=t.device) / h)
    a = t[:, None] * 1000.0 * f[None]; return torch.cat([torch.sin(a), torch.cos(a)], 1)


class Denoiser15(nn.Module):
    def __init__(self, width=512, layers=12, heads=8, mode='prefix', nout=None, nq=NQ, lmax=L_MAX, rem=False, spots=False):
        super().__init__(); assert mode in ('prefix', 'additive'); self.mode = mode; nout = 1 + nq if nout is None else nout; self.nq = nq   # lookjob16: nq 26 with aberrations
        self.cfg = dict(width=width, layers=layers, heads=heads, mode=mode, nout=nout, nq=nq)
        if lmax != L_MAX: self.cfg['lmax'] = lmax          # lookjob17: token rows up to 16 elements + stop (lmax 18); older nets keep 12
        self.inp = nn.Linear(NC + 4, width); self.inp_lvl = nn.Linear(NC, width, bias=False); nn.init.zeros_(self.inp_lvl.weight)
        self.pos = nn.Parameter(torch.zeros(lmax + NPRE, width, dtype=F32)); self.lmax = lmax
        if mode == 'additive': self.cond = nn.Sequential(nn.Linear(NS15 + 2 * nq + 2 * NB + 64, width), nn.SiLU(), nn.Linear(width, width))
        else:
            self.cond = nn.Sequential(nn.Linear(NS15 + 64, width), nn.SiLU(), nn.Linear(width, width))
            self.spec_tok = nn.Sequential(nn.Linear(NS15, width), nn.SiLU(), nn.Linear(width, width))
            self.q_tok = nn.Sequential(nn.Linear(2 * nq, width), nn.SiLU(), nn.Linear(width, width))
            self.bar_emb = nn.Parameter(torch.randn(NB, 2, width, dtype=F32) * 0.02); self.type_emb = nn.Parameter(torch.randn(NPRE, width, dtype=F32) * 0.02)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, NC))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, nout))
        if rem:                                            # lookjob17: per-element removability head (logit good after removing it, headroom after)
            self.cfg['rem'] = True; self.rem_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 2))
        if spots:                                          # tune17: spot-diagram ask (encoder) + prediction (head), both zero-init (lens.spot_arm)
            from lens import spot_arm as SPA; assert mode == 'additive'
            self.cfg['spots'] = True; self.spot_enc = SPA.SpotEncoder(width); self.spot_head = SPA.SpotHead(width)

    def forward(self, z, kind, cem, spec, q, qm, bv, bm, t, real, lvl=None, heads=False, rem=0, spot=None, spot_given=None):
        """z (B, L, NC) noisy normalised numbers; kind (B, L); cem (B, L); spec (B, 7) spec15 features; q, qm (B, NQ)
        normalised quality numbers and given-mask; bv, bm (B, NB) bar bits and given-mask; t (B,); real (B, L) bool;
        lvl (B, L, NC) per-field noise level sqrt(alpha_bar) (infilling; None = every field at t). Returns the noise
        estimate (B, L, NC), and the head outputs (B, nout) if heads."""
        dt = z.dtype; L = z.shape[1]; k = Fn.one_hot(kind.long(), 3).to(dt); qm = qm.to(dt); bm = bm.to(dt); bv = bv.to(dt)
        h = self.inp(torch.cat([z, k, cem[..., None].to(dt)], -1))
        if lvl is not None: h = h + self.inp_lvl((lvl - SG.alpha_bar(t).sqrt()[:, None, None]).to(dt))
        te = time_embed(t)
        if self.mode == 'additive':
            c = self.cond(torch.cat([spec, q * qm, qm, bv * bm, bm, te], 1))
            if spot is not None: c = c + self.spot_enc(spot.to(dt), spot_given)   # tune17: spot ask (given fields only)
            h = h + self.pos[NPRE:NPRE + L][None] + c[:, None]; npre = 0
            keep = real
        else:
            bar = (bm[..., None] * (self.bar_emb[None, :, 0] * (1 - bv[..., None]) + self.bar_emb[None, :, 1] * bv[..., None])).sum(1)
            pre = torch.stack([self.spec_tok(spec), bar, self.q_tok(torch.cat([q * qm, qm], 1))], 1) + self.type_emb[None]
            h = torch.cat([pre, h], 1) + self.pos[:NPRE + L][None] + self.cond(torch.cat([spec, te], 1))[:, None]; npre = NPRE
            keep = torch.cat([torch.ones(len(z), NPRE, dtype=torch.bool, device=z.device), real], 1)
        bias = torch.zeros(keep.shape, device=z.device, dtype=h.dtype).masked_fill(~keep, float('-inf'))[:, None, None, :]
        for b in self.blocks: h = b(h, bias)
        h = h[:, npre:]; eps = self.out(h)
        if not heads: return eps
        w = real.to(h.dtype)[..., None]; pooled = (h * w).sum(1) / w.sum(1).clamp(min=1)
        out = (eps, self.head(pooled)) + ((self.rem_head(h[-rem:]),) if rem else ())   # lookjob17: the last `rem` rows also get the per-token removability head (B_rem, L, 2)
        return out + (self.spot_head(pooled),) if spot is not None else out   # tune17: predicted spots (B, 720) last when spots were passed


def nparams(net): return sum(p.numel() for p in net.parameters())


# ------------------------------------------------------------------------------------------------------------ training
def prep15(tok, S, norm, Q=None, qn=None, bv=None, bm=None, pol=None, device=None):
    """Training tensors for token rows tok (B, L, NF): x0 (normalised fields, float32), m, kind, cem, spec (spec15), q,
    qm, bv, bm (uint8 / bool), pol (int8: polish outcome of the row as a start, 1 good, 0 not, -1 unknown), S_raw
    (float32 spec rows for the physics loss)."""
    tok = np.asarray(TK.widen(tok) if SG.ASPH else tok, np.float32); n = len(tok); m = SG.field_mask(tok); kind = tok[..., TK.K['kind']]; dev = device
    if Q is None: nq = len(qn.mu) if qn is not None else NQ; q = np.zeros((n, nq), np.float32); qm = np.zeros((n, nq), bool)
    else: Q = np.asarray(Q, float); qm = np.isfinite(Q); q = np.where(qm, qn.fwd(np.nan_to_num(Q)), 0.0).astype(np.float32)
    bv = np.zeros((n, NB), np.uint8) if bv is None else np.asarray(bv, np.uint8); bm = np.zeros((n, NB), bool) if bm is None else np.asarray(bm, bool)
    S = np.asarray(S, np.float64).copy(); S[:, 4] = np.minimum(np.nan_to_num(S[:, 4], posinf=1e3), 1e3)
    T = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(device=dev, dtype=dt)
    return dict(x0=T(np.where(m, norm.fwd(tok[..., CI].astype(np.float64)), 0.0), F32), m=T(m, torch.bool), kind=T(kind, torch.int8),
                cem=T(tok[..., TK.K['cem']] > 0.5, torch.bool), spec=T(spec15(S), F32), q=T(q, F32), qm=T(qm, torch.bool),
                bv=T(bv, torch.uint8), bm=T(bm, torch.bool), pol=T(np.full(n, -1) if pol is None else pol, torch.int8), S_raw=T(S, F32))


def sample_known(kind, fm, gen, mix=MIX):
    """(B, L, NC) known-field mask per the infilling task of each row, and the task index (0 = plain)."""
    B, L = kind.shape; dev = kind.device; names = list(mix); p = torch.tensor([mix[n] for n in names], device=dev, dtype=F32)
    task = torch.multinomial(p, B, replacement=True, generator=gen); known = torch.zeros(B, L, NC, dtype=torch.bool, device=dev)
    el = kind == TK.ELEM; real = kind != TK.PAD; ntok = real.sum(1); u = lambda *s: torch.rand(*s, generator=gen, device=dev, dtype=F32)
    tok_i = torch.arange(L, device=dev)[None]; T = {n: torch.zeros(B, dtype=torch.bool, device=dev) for n in MIX}; T.update({n: task == i for i, n in enumerate(names)})
    gl = torch.zeros(NC, dtype=torch.bool, device=dev); gl[GLS] = True
    known |= T['glass'][:, None, None] & el[..., None] & gl[None, None]
    s = (u(B) * ntok).long(); ln = 1 + (u(B) * 3).long(); gen_tok = (tok_i >= s[:, None]) & (tok_i < (s + ln)[:, None])
    span_known = ~gen_tok[..., None].expand(B, L, NC).clone(); prev = tok_i == (s - 1)[:, None]
    span_known[..., CONT.index('space')] &= ~prev                                       # the gap in front of the span is generated too
    known |= T['span'][:, None, None] & span_known
    stop = (kind == TK.STOP).to(F32).argmax(1); front = u(B) < 0.5
    grp = torch.where(front[:, None], tok_i < stop[:, None], tok_i > stop[:, None]); known |= T['group'][:, None, None] & grp[..., None]
    fc = torch.ones(NC, dtype=torch.bool, device=dev); fc[CURV] = False; fs = torch.ones(NC, dtype=torch.bool, device=dev); fs[SPC] = False
    known |= T['curv'][:, None, None] & fc[None, None]; known |= T['spacing'][:, None, None] & fs[None, None]
    r = 0.2 + 0.6 * u(B); known |= T['random'][:, None, None] & (u(B, L, NC) < r[:, None, None])
    known &= fm; none_gen = ~(fm & ~known).flatten(1).any(1); known[none_gen] = False; task = torch.where(none_gen, torch.zeros_like(task), task)
    return known, task


def raw_of(zn, mu, sd, fm): return torch.where(fm, zn * sd + mu, torch.zeros_like(zn))


def phys_term(xh, x0, fm, kind, cem, S, w, mu, sd):
    """Physics consistency on rows with weights w: sum(w x log(1 + Huber)) / rows (float64; fixed shapes, compilable)."""
    lp = TP.phys_loss(raw_of(xh.double(), mu, sd, fm), raw_of(x0.double(), mu, sd, fm), kind, cem, S.double())
    return (w.double() * lp).sum() / len(w)


class Loss15:
    """The lookjob15 training loss: infilling diffusion loss + heads + physics (cfg keys: mix, p_all, p_q, p_each, p_bar,
    lam_q, lam_pol, phys_frac, phys_tmax). The physics term is computed on the first phys_frac x B rows of the batch
    (the batch is a random draw, so any fixed subset is random), at a fixed shape so it can be compiled."""
    def __init__(self, norm, cfg=None, compile_phys=False):
        self.cfg = dict(mix=MIX, p_all=0.15, p_q=0.10, p_each=0.15, p_bar=0.30, lam_q=0.1, lam_pol=0.2, phys_frac=0.25, phys_tmax=0.5, **(cfg or {}))
        self.mu = torch.tensor(norm.mu, dtype=torch.float64); self.sd = torch.tensor(norm.sd, dtype=torch.float64)
        self.phys = torch.compile(phys_term, dynamic=False) if compile_phys else phys_term

    def __call__(self, net, D, i, gen, lam_phys=0.0):
        c = self.cfg; x0, fm = D['x0'][i], D['m'][i]; B = len(x0); dev = x0.device; kind = D['kind'][i].long(); cemb = D['cem'][i]; real = kind != TK.PAD
        r = lambda *s: torch.rand(*s, generator=gen, device=dev, dtype=F32)
        t = r(B) * 0.999 + 0.001; ab = SG.alpha_bar(t)
        known, task = sample_known(kind, fm, gen, c['mix'])
        soft = (task > 0) & (r(B) < P_SOFT); tk = torch.where(soft, t * r(B), torch.zeros_like(t)); abk = torch.where(tk > 0, SG.alpha_bar(tk), torch.ones_like(tk))
        lvl = torch.where(known, abk.sqrt()[:, None, None], ab.sqrt()[:, None, None])
        eps = torch.randn(x0.shape, generator=gen, device=dev, dtype=F32) * fm; z = (lvl * x0 + (1 - lvl ** 2).clamp(min=0).sqrt() * eps) * fm
        allk = r(B, 1) >= c['p_all']; nq = D['q'].shape[1]; qk = allk & (r(B, 1) >= c['p_q']) & (r(B, nq) >= c['p_each'])
        bk = allk & (r(B, len(BARS15)) >= c['p_bar']).repeat_interleave(3, 1)
        qm = D['qm'][i] & qk; bm = D['bm'][i] & bk
        pred, hout = net(z, kind, cemb, D['spec'][i], D['q'][i], qm, D['bv'][i], bm, t, real, lvl=lvl, heads=True)
        pred = pred.float(); hout = hout.float(); g = fm & ~known
        l_eps = (((pred - eps) * g) ** 2).sum() / g.sum().clamp(min=1); total = l_eps; parts = dict(eps=l_eps.detach())
        if lam_phys > 0:
            n = max(1, int(round(c['phys_frac'] * B))); sa = ab.sqrt()[:n, None, None]; s1 = (1 - ab).sqrt()[:n, None, None]
            xh = torch.where(g[:n], ((z[:n] - s1 * pred[:n]) / sa).clamp(-5, 5), x0[:n]); w = ab[:n] * (t[:n] < c['phys_tmax']).to(F32)
            l_phys = self.phys(xh, x0[:n], fm[:n], kind[:n], cemb[:n], D['S_raw'][i][:n], w, self.mu.to(dev), self.sd.to(dev))
            total = total + lam_phys * l_phys.float(); parts['phys'] = l_phys.detach()
        if c['lam_q'] > 0:
            mq = D['qm'][i] & ~qm; l_q = (((hout[:, 1:1 + nq] - D['q'][i]) ** 2) * mq).sum() / mq.sum().clamp(min=1); total = total + c['lam_q'] * l_q; parts['q'] = l_q.detach()
        if c['lam_pol'] > 0:
            y = D['pol'][i]; mp = (y >= 0).to(F32)
            l_p = (Fn.binary_cross_entropy_with_logits(hout[:, 0], y.clamp(min=0).to(F32), reduction='none') * mp).sum() / mp.sum().clamp(min=1)
            total = total + c['lam_pol'] * l_p; parts['pol'] = l_p.detach()
        return total, parts


def noise_loss(net, D, i, t_value, seed=0):
    """Held-out noise loss at one time, every field generated, everything given (plain rows): EMA net, no grad."""
    x0, fm = D['x0'][i], D['m'][i]; B = len(x0); dev = x0.device; g = torch.Generator(device=dev).manual_seed(seed)
    t = torch.full((B,), float(t_value), device=dev, dtype=F32); ab = SG.alpha_bar(t)[:, None, None]
    eps = torch.randn(x0.shape, generator=g, device=dev, dtype=F32) * fm; z = ab.sqrt() * x0 + (1 - ab).sqrt() * eps; kind = D['kind'][i].long()
    p = net(z, kind, D['cem'][i], D['spec'][i], D['q'][i], D['qm'][i], D['bv'][i], D['bm'][i], t, kind != TK.PAD, lvl=ab.sqrt().expand_as(z)).float()
    return float((((p - eps) * fm) ** 2).sum() / fm.sum().clamp(min=1))


# ------------------------------------------------------------------------------------------------------------ sampling
AB0_MIN_N = 6       # default ask (2026-12-21): every aberration number asked = 0 from this many elements up
ASK_AB0 = __import__('os').environ.get('LJ_ASK_AB0', '1') == '1'   # LJ_ASK_AB0=0: back to plain QGOOD


def default_want(struct_tok, qn):
    """The ask used when sample() gets want=None: QGOOD, plus all ab_* = 0 for rows with >= AB0_MIN_N elements
    (held-out gates: about +25% good per start on the lookjob17 network at 6-14 elements, 2026-12-21; network 19, 27.3 -> 29.2 per 100, 2026-12-24; 4-5 elements
    did a little worse, so they keep plain QGOOD). Nets whose Q has no aberration columns get plain QGOOD."""
    w = dict(QGOOD)
    if not ASK_AB0: return w
    nq = len(qn.mu) if qn is not None else NQ; ab = [k for k in SG.QI_ALL if k.startswith('ab_') and SG.QI_ALL[k] < nq]
    if ab:
        st = np.asarray(struct_tok, float); n_el = (st[..., TK.K['kind']] == TK.ELEM).sum(1)
        v = np.where(n_el >= AB0_MIN_N, 0.0, np.nan); w.update({k: v for k in ab})
    return w


@torch.no_grad()
def sample(net, norm, qn, struct_tok, S, want=None, bar=('lj16', 3), split=(2.0, 1.0), steps=50, seed=0, clip=5.0, known=None, known_tok=None,
           t_known=0.0, init_tok=None, t0=None, snap_glass_at=None, heads_at=None, dtype=F32, spot=None, spot_given=None, w_spot=1.5,
           asph_free=False):
    """New numbers for given structures (struct_tok gives kind and cem per token). want: quality numbers asked (raw
    units, default default_want(): QGOOD + aberrations 0 at 6+ elements); bar: (bar name, level) asked as bits (None = no bits). split = (w_bar, w_q): noise
    estimate eps_none + w_bar (eps_bar - eps_none) + w_q (eps_bar,q - eps_bar); split = None: plain conditional estimate
    (w = 1). known / known_tok / t_known (infilling): fields taken from known_tok at noise level t_known (0 = exact).
    init_tok, t0: re-noise from those lenses. snap_glass_at: at that t the generated glass is snapped to the catalogue
    and held. heads_at: t at which the head outputs are recorded. Returns (token rows, heads or None); glass -1 where
    generated (tokens.from_tokens snaps it). tune17 spot arm: spot (B, 720) encoded landings asked on the fields in
    spot_given (B, 5), guidance + w_spot (eps_spot - eps_bar,q).
    Round B (LJ_ASPH=1): rows come back with the four asphere fields; they are held at 0 (spherical) unless asph_free, or
    given by known / known_tok. Their noise comes from a second generator, so the other numbers do not change."""
    from lens import glass as TG
    st = np.asarray(TK.widen(struct_tok) if SG.ASPH else struct_tok, float); B, L = st.shape[:2]; dev = next(net.parameters()).device; g = torch.Generator(device=dev).manual_seed(int(seed))
    if SG.ASPH:
        g2 = torch.Generator(device=dev).manual_seed(int(seed) + 7919)
        if known_tok is not None: known_tok = TK.widen(known_tok)
        if init_tok is not None: init_tok = TK.widen(init_tok)
        if known is not None and np.shape(known)[-1] < NC: known = np.concatenate([np.asarray(known, bool), np.zeros(np.shape(known)[:-1] + (NC - np.shape(known)[-1],), bool)], -1)
    rn = lambda: torch.randn(B, L, NC, generator=g, device=dev, dtype=dtype) if not SG.ASPH else torch.cat(
        [torch.randn(B, L, SG.NC0, generator=g, device=dev, dtype=dtype), torch.randn(B, L, NC - SG.NC0, generator=g2, device=dev, dtype=dtype)], -1)
    fm = torch.tensor(SG.field_mask(st), device=dev); kind = torch.tensor(st[..., TK.K['kind']], device=dev).long()
    cem = torch.tensor(st[..., TK.K['cem']] > 0.5, device=dev); real = kind != TK.PAD; spec = torch.tensor(spec15(S), device=dev, dtype=dtype)
    q, qm = SG.ask(B, qn, default_want(st, qn) if want is None else want); qt = torch.tensor(q, device=dev, dtype=dtype); qmt = torch.tensor(qm, device=dev)
    if bar is not None: bv, bm = ask_bits(B, *bar)
    else: bv, bm = np.zeros((B, NB), np.uint8), np.zeros((B, NB), bool)
    bvt = torch.tensor(bv, device=dev); bmt = torch.tensor(bm, device=dev); z0q = torch.zeros_like(qmt); z0b = torch.zeros_like(bmt)
    kn = torch.zeros(B, L, NC, dtype=torch.bool, device=dev) if known is None else torch.tensor(known, device=dev) & fm
    kx = torch.zeros(B, L, NC, device=dev, dtype=dtype) if known_tok is None else torch.tensor(np.where(fm.cpu().numpy(), norm.fwd(np.asarray(known_tok, float)[..., CI]), 0.0), device=dev, dtype=dtype)
    abk = SG.alpha_bar(torch.tensor(float(t_known), device=dev, dtype=dtype)) if t_known > 0 else torch.tensor(1.0, device=dev, dtype=dtype)
    if SG.ASPH and not asph_free: kn[..., SG.ASPH_I] |= fm[..., SG.ASPH_I]   # held: 0 (spherical), or known_tok's aspheres
    kn0 = kn.clone(); ek = rn() * fm
    z = rn() * fm; ts = torch.linspace(0.999, 0.001, steps + 1, dtype=dtype, device=dev)
    if init_tok is not None:
        xi = torch.tensor(np.where(fm.cpu().numpy(), norm.fwd(np.asarray(init_tok, float)[..., CI]), 0.0), device=dev, dtype=dtype)
        a0 = SG.alpha_bar(torch.tensor(float(t0), dtype=dtype, device=dev)); z = (a0.sqrt() * xi + (1 - a0).sqrt() * z) * fm
        ts = torch.linspace(float(t0), 0.001, max(2, int(round(steps * float(t0)))) + 1, dtype=dtype, device=dev)
    if spot is not None: spt = torch.tensor(np.asarray(spot, np.float32), device=dev); sgt = torch.tensor(np.asarray(spot_given, bool), device=dev)
    hrec = None; mu = torch.tensor(norm.mu, device=dev, dtype=torch.float64); sd = torch.tensor(norm.sd, device=dev, dtype=torch.float64)
    for a_, b_ in zip(ts[:-1], ts[1:]):
        aa, ab_ = SG.alpha_bar(a_), SG.alpha_bar(b_); tt = torch.full((B,), float(a_), device=dev, dtype=dtype)
        lvl = torch.where(kn, abk.sqrt(), aa.sqrt()).to(dtype); zin = torch.where(kn, abk.sqrt() * kx + (1 - abk).clamp(min=0).sqrt() * ek, z) * fm
        e = lambda q_, qm_, bv_, bm_, hd=False, **k_: net(zin, kind, cem, spec, q_, qm_, bv_, bm_, tt, real, lvl=lvl, heads=hd, **k_)
        ebq, hout = e(qt, qmt, bvt, bmt, True)
        if split is not None:
            en = e(qt, z0q, bvt, z0b); eb = e(qt, z0q, bvt, bmt); eps = en + split[0] * (eb - en) + split[1] * (ebq - eb)
        else: eps = ebq
        if spot is not None: eps = eps + w_spot * (e(qt, qmt, bvt, bmt, spot=spt, spot_given=sgt) - ebq)
        if heads_at is not None and hrec is None and float(a_) <= heads_at: hrec = hout.float().cpu().numpy()
        eps = eps.to(dtype) * fm; x0 = ((z - (1 - aa).sqrt() * eps) / aa.sqrt()).clamp(-clip, clip)
        if snap_glass_at is not None and float(a_) <= snap_glass_at and not bool((kn[..., GLS] | ~fm[..., GLS]).all()):
            el = (kind == TK.ELEM) & ~kn[..., GLS[0]]; raw = x0[..., GLS].double() * sd[GLS] + mu[GLS]
            gi = TG.snap_glass3(raw[el].cpu().numpy()); ref = torch.tensor(TG.REF3[gi], device=dev, dtype=torch.float64)
            sub = kx[..., GLS].clone(); sub[el] = ((ref - mu[GLS]) / sd[GLS]).to(dtype); kx[..., GLS] = sub; kn[..., GLS] |= el[..., None]
        eps = (z - aa.sqrt() * x0) / (1 - aa).sqrt(); z = (ab_.sqrt() * x0 + (1 - ab_).sqrt() * eps) * fm
    zf = torch.where(kn & (t_known == 0), kx, z)
    out = st.copy(); out[..., CI] = np.where(fm.cpu().numpy(), norm.inv(zf.double().cpu().numpy()), 0.0)
    glass_known = kn0[..., GLS[0]].cpu().numpy() & (t_known == 0)
    gl = np.where(glass_known, np.asarray(known_tok)[..., TK.K['glass']], -1) if known_tok is not None else np.full(out.shape[:2], -1)
    out[..., TK.K['glass']] = np.where(kind.cpu().numpy() == TK.ELEM, gl, 0)
    return out, hrec


# ------------------------------------------------------------------------------------------------------------ files
def save_net(path, ema_state, cfg, norm, qn, extra=None):
    """net.pt (tensors only, loads with weights_only): EMA weights, cfg, normalisation, bars."""
    t = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64, device='cpu')
    torch.save(dict(ema={k: v.detach().cpu() for k, v in ema_state.items()}, cfg=dict(cfg), bars=list(BARS15), mu=t(norm.mu), sd=t(norm.sd), qmu=t(qn.mu), qsd=t(qn.sd),
                    **(extra or {})), path + '.tmp')
    import os; os.replace(path + '.tmp', path)


def load_net(path, device=None):
    """(EMA network in eval mode, Norm, QNorm, saved dict)."""
    from lens import glass as TG
    dev = device or TG.DEV; d = torch.load(path, map_location=dev, weights_only=True); net = Denoiser15(**d['cfg']).float().to(dev)
    mu, sd = d['mu'].detach().cpu().numpy(), d['sd'].detach().cpu().numpy()
    if len(mu) < NC: d['ema'] = widen_state(d['ema'], len(mu)); mu, sd = widen_norm(mu, sd)   # round B: older network, asphere fields added
    net.load_state_dict(d['ema']); net.eval()
    nz = lambda k: d[k].detach().cpu().numpy()
    return net, SG.Norm(d=dict(mu=mu, sd=sd)), SG.QNorm(d=dict(mu=nz('qmu'), sd=nz('qsd'))), d


def widen_state(sd_, nc_old):
    """State dict of a network with nc_old generated numbers -> this module's NC: zero input columns, zero output rows.
    Inputs of the new fields are 0 for spherical lenses, so a widened network computes exactly what the old one did."""
    out = dict(sd_); add = NC - nc_old
    w = sd_['inp.weight']; out['inp.weight'] = torch.cat([w[:, :nc_old], w.new_zeros(w.shape[0], add), w[:, nc_old:]], 1)
    w = sd_['inp_lvl.weight']; out['inp_lvl.weight'] = torch.cat([w, w.new_zeros(w.shape[0], add)], 1)
    w = sd_['out.1.weight']; out['out.1.weight'] = torch.cat([w, w.new_zeros(add, w.shape[1])], 0)
    b = sd_['out.1.bias']; out['out.1.bias'] = torch.cat([b, b.new_zeros(add)], 0)
    return out


def widen_norm(mu, sd):
    add = NC - len(mu); return np.concatenate([mu, np.zeros(add)]), np.concatenate([sd, np.full(add, SG.ASPH_SD)])
