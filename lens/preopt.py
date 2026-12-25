"""Third-order pre-optimisation: a cheap way to move a random lens towards the region where good lenses live.

No real ray is traced. From the two paraxial rays of lens.seidel (marginal and chief) it forms, per design:
  - the third-order transverse aberrations in the image (um): spherical at the rim, coma, tangential and sagittal
    astigmatism + field curvature at two field points, relative distortion, axial and lateral colour;
  - the same per surface ("surface loading": small contributions per surface keep the higher orders small, the
    classical designer's rule), at a low weight;
  - the geometry rules of the bar (model._eval_topo's margins), with the clear apertures taken from the paraxial
    ray heights and the bar's vignetted pupils, aimed `mpush` inside every limit.
A batched Levenberg-Marquardt (finite-difference Jacobian, as criteria.polish) reduces these residuals with the layout
and glasses fixed. The problem is under-determined (about 10 aberration targets, 4N+1 variables), so a random start
moves to a nearby solution: variety is kept. Third order is not the real optimum (fast lenses balance it against
fifth order); the result is a start for the real-ray polish, not a design."""
import os
import numpy as np, torch
from lens import glass as TG, models

FORM_W = float(os.environ.get('LJ_FORM_W', 8.0))      # third-order stage: weight of the lj19 thickness / length residuals
CFG = dict(tol_um=15.0, col_um=20.0, load=0.03, mpush=0.2, iters=40, fields=((0.7, 0.75), (1.0, 0.6)),
           rays=False, ray_tol_um=15.0, ray_w=1.0)
# rays=True adds a few real rays (14 meridional rays at the d line: 4 on axis, 5 at 0.7 field, 5 at the corner, inside the
# bar's vignetted pupils). Their transverse errors against the chief ray, at one common best-focus shift, enter as
# residuals: every order of spherical aberration and coma, which third order misses at f/2 and faster.
from lens.rt import trace as _trace


def _resid_topo(M, X, G, t, spec, cfg):
    """Residuals (B, R) of one layout; also the per-design paraxial rule margins' minimum (B,) for reporting."""
    BR = M.BAR; curv, thick, n, stop, f0 = M.build(X, G, t); B, S = curv.shape; L = M.LAYOUTS[t][0]
    fmm, fno, hf, bf_lo, bf_hi = spec[:, 0], spec[:, 1], spec[:, 2], spec[:, 3], spec[:, 4]
    zep = M.entrance_pupil(curv, thick, n, stop)
    y, u = 0.5 / fno, torch.zeros(B); ub = torch.tan(torch.deg2rad(hf)); yb = -zep * ub
    nb = torch.ones(B); dnb = torch.zeros(B); H = ub * y - u * yb; rows, Y, YB = [], [], []
    for s in range(S):
        c = curv[:, s]; na = n[:, s, 0]; dna = n[:, s, 1] - n[:, s, 2]; Y.append(y); YB.append(yb)
        A = nb * (u + y * c); Ab = nb * (ub + yb * c)
        u2 = (nb * u - y * c * (na - nb)) / na; ub2 = (nb * ub - yb * c * (na - nb)) / na
        d_un = u2 / na - u / nb; S1 = -A * A * y * d_un; S2 = -A * Ab * y * d_un; S3 = -Ab * Ab * y * d_un
        S4 = -H * H * c * (1 / na - 1 / nb); d_dn = dna / na - dnb / nb; C1 = A * y * d_dn; C2 = Ab * y * d_dn
        S5a = -Ab * Ab * Ab * y * d_un; S5b = Ab * S4                    # distortion = (S5a + S5b) / A, kept apart: no division per surface
        rows.append(torch.stack([S1, S2, S3, S4, C1, C2, S5a, S5b, A], 1))
        u, ub, nb, dnb = u2, ub2, na, dna
        if s < S - 1: y = y + thick[:, s] * u; yb = yb + thick[:, s] * ub
    per = torch.stack(rows, 1); Asafe = torch.where(per[..., 8].abs() > 1e-9, per[..., 8], torch.full_like(per[..., 8], 1e-9))
    S5 = ((per[..., 6] + per[..., 7]) / Asafe).sum(1); sm = per[..., :6].sum(1); k = 1.0 / (2 * nb * u); um = fmm * 1000.0
    tol = cfg['tol_um']; r = [k * sm[:, 0] * um / tol]
    for eta, rho in cfg['fields']:
        r += [k * 3 * sm[:, 1] * eta * rho ** 2 * um / tol, k * (3 * sm[:, 2] + sm[:, 3]) * eta ** 2 * rho * um / tol,
              k * (sm[:, 2] + sm[:, 3]) * eta ** 2 * rho * um / tol, k * sm[:, 5] * eta * um / BR['lat']['strict']]
    r += [k * S5 / torch.tan(torch.deg2rad(hf)) / BR['dist']['strict'], k * sm[:, 4] * um / cfg['col_um']]
    R = [torch.stack(r, 1), (k[:, None, None] * per[..., :3] * um[:, None, None] / tol * cfg['load']).reshape(B, -1)]
    if cfg.get('rays'):
        p7, pc = (v[:, None] for v in M.pupils_of(BR, fmm, fno)[::2]); E, Dm, W, Hr = [], [], [], []; five = lambda p: torch.cat([0 * p, -p, -p / 2, p / 2, p], 1)
        for frac, pys in ((0.0, TG.T([[0.0, 0.5, 0.70710678, 0.8660254, 1.0]], TG.DT).expand(len(fmm), -1)), (0.7, five(p7)), (1.0, five(pc))):
            O, Dd = TG.launch(zep, fno, hf * frac, 0 * pys, pys); P_, D_, ok_, H_ = _trace(curv, thick, n, O, Dd, 0); Hr.append(H_)
            yy = P_[..., 1]; mm_ = D_[..., 1] / D_[..., 2]; okc = ok_[:, :1] & ok_[:, 1:]            # first ray of each field: the chief ray
            E.append(torch.where(okc, yy[:, 1:] - yy[:, :1], torch.zeros_like(yy[:, 1:]))); Dm.append(torch.where(okc, mm_[:, 1:] - mm_[:, :1], torch.zeros_like(yy[:, 1:]))); W.append(okc)
        E, Dm, W = torch.cat(E, 1), torch.cat(Dm, 1), torch.cat(W, 1)
        dz = -(E * Dm).sum(1) / torch.clamp((Dm * Dm).sum(1), min=1e-12)                          # least-squares focus shift, all rays
        er = (E + dz[:, None] * Dm) * um[:, None] / cfg['ray_tol_um'] * cfg['ray_w']
        R.append(torch.where(W, er, torch.full_like(er, 3.0 * cfg['ray_w'])))                     # a ray that cannot pass: a fixed cost
    # geometry rules with paraxial apertures (the bar's vignetted pupils), as model._eval_topo
    Ya = torch.stack(Y, 1).abs(); Yb = torch.stack(YB, 1).abs(); p7, pc = (v[:, None] for v in M.pupils_of(BR, fmm, fno)[::2])
    Hh = torch.maximum(Ya, torch.maximum(0.7 * Yb + p7 * Ya, Yb + pc * Ya)) * BR['hfac']; c = curv; tk = thick; fm = fmm
    if cfg.get('rays'): Hh = torch.maximum(Hh, torch.stack(Hr, 0).max(0).values * BR['hfac'])     # real ray heights where they are larger (fast lenses)
    sag = lambda cc, h: cc * h * h / (1 + torch.sqrt(torch.clamp(1 - (cc * h) ** 2, min=1e-12)))
    LIM = BR['lim']; mg = []; el = [s for s, (_, _, m) in enumerate(L) if m >= 0]
    for s in range(S - 1):
        h = torch.maximum(Hh[:, s], Hh[:, s + 1]); ctr = tk[:, s] * fm
        edge = (tk[:, s] + sag(c[:, s + 1], torch.minimum(h, Hh[:, s + 1])) - sag(c[:, s], torch.minimum(h, Hh[:, s]))) * fm
        if s in el: mg += [ctr - LIM['glass_centre'], edge - max(LIM['glass_edge'], BR['manuf']['edge'])]
        elif s in (stop - 1, stop):
            hi = Hh[:, stop]; e_iris = (tk[:, s] + sag(c[:, s + 1], hi) - sag(c[:, s], hi)) * fm; mg += [e_iris - LIM['air'], edge - LIM['air']]
            if BR.get('iris'):
                r16 = Ya[:, stop] * torch.clamp(fno / BR['iris']['fno'], max=1.0)
                mg.append((tk[:, s] + sag(c[:, s + 1], r16) - sag(c[:, s], r16)) * fm - BR['iris']['gap'])
            if BR.get('stop_space') and s == (stop if stop <= S - 2 else stop - 1):  # lj15: room for the iris (once per lens)
                sp = ((tk[:, stop - 1] if stop >= 1 else 0.0) + (tk[:, stop] if stop <= S - 2 else 0.0)) * fm
                mg.append(sp - M.stop_space(BR, fm) * (0.5 if stop in (0, S - 1) else 1.0))
        else: mg += [ctr - LIM['air'], edge - LIM['air']]
    mg.append((0.95 - (Hh * c.abs()).max(1).values) * 10)
    lastb = el[-1] + 1; bf = tk[:, lastb:].sum(1) * fm; mg += [bf - bf_lo, torch.clamp(bf_hi - bf, max=50.0)]
    wd = BR.get('wide'); scl = torch.clamp(wd['k'] * wd['diag_mm'] / fm, min=1.0) if wd else torch.ones(B)
    mg.append((BR['track_max_f'] * scl - tk.sum(1)) * fm)
    mf = BR['manuf']; same = None
    if BR.get('mfg'):                                                                 # manuf: same rules at the paraxial apertures (lens.manuf)
        phs = torch.stack([(n[:, s, 0] - 1) * (c[:, s] - c[:, s + 1]) + (n[:, s, 0] - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / n[:, s, 0] for s in el], 1)
        same = M._MF.signed_power(phs, M.TOPOS[t][0]) < 0; mg += list(M._MF.air_gaps(lambda s, r: sag(c[:, s], r), tk, Hh, el, fm, BR['mfg']).unbind(1))
    for j, s in enumerate(el):
        mg.append((BR['thick_max_f'] * scl - tk[:, s]) * fm)
        ns_ = n[:, s, 0]; ph = (ns_ - 1) * (c[:, s] - c[:, s + 1]) + (ns_ - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / ns_
        pw = torch.sqrt(ph * ph + 1e-12); mg.append(((pw if same is None else torch.where(same[:, j], -pw, pw)) - M.POWER_MIN) * 20)
        if not (mf.get('front_free') and j == 0): mg.append((mf['steep'] - torch.maximum(c[:, s].abs() * Hh[:, s], c[:, s + 1].abs() * Hh[:, s + 1])) * 10)
        mg.append(tk[:, s] * fm - 2 * torch.maximum(Hh[:, s], Hh[:, s + 1]) * fm / mf['dt'])
    MG = torch.stack(mg, 1); R.append(torch.clamp(cfg['mpush'] - MG, min=0) / 0.1)
    if BR.get('el_cap'):                                                              # lj19: per-element thickness and length here too; without them 1 of 6 starts was valid after this stage, 4 of 6 failing the length
        cq = M.cap_ratio(BR, torch.stack([tk[:, s] for s in el], 1) * fm[:, None], 2 * torch.stack([torch.maximum(Hh[:, s], Hh[:, s + 1]) for s in el], 1) * fm[:, None])
        R.append(M.form_parts(dict(cap_q=cq, len_q=M.len_ratio(BR, tk.sum(1), fm)), BR) * FORM_W)
    if cfg.get('tix'):                                                                # lookjob16: thickness vs diameter (model.TIX_MED), soft
        tx = cfg['tix']; med = lambda s: torch.where(c[:, s] - c[:, s + 1] >= 0, torch.full((B,), M.TIX_MED[0]), torch.full((B,), M.TIX_MED[1]))
        te = torch.stack([torch.log(torch.clamp(tk[:, s], min=1e-6) / torch.clamp(2 * torch.maximum(Hh[:, s], Hh[:, s + 1]), min=1e-6) / med(s)) for s in el], 1)
        R.append(torch.clamp(te - tx['el_start'], min=0) / tx['scale'] * tx['w']); R.append((torch.clamp(te.mean(1) - tx['start'], min=0) / tx['scale'] * tx['w'])[:, None])
    R.append(torch.where(f0 > 0, torch.zeros(B), torch.full((B,), 30.0))[:, None])
    return torch.nan_to_num(torch.cat(R, 1), nan=1e3, posinf=1e3, neginf=-1e3), MG.min(1).values, torch.stack(r, 1)


def _lm(M, X, G, t, S, cfg):
    B, D = X.shape; lam = torch.full((B,), 1e-2); f = lambda x, g, s: _resid_topo(M, x, g, t, s, cfg)[0]
    r = f(X, G, S); cost = (r ** 2).sum(1); c0 = cost.clone()
    for _ in range(cfg['iters']):
        h = 1e-6 * torch.clamp(X.abs(), min=1e-2); Xp = X[None] + torch.eye(D)[:, None, :] * h.T[:, :, None]
        rp = f(Xp.reshape(-1, D), G.repeat(D, 1), S.repeat(D, 1))
        J = torch.nan_to_num(((rp.reshape(D, B, -1) - r[None]) / h.T[:, :, None]).permute(1, 2, 0), nan=0.0, posinf=0.0, neginf=0.0)
        A = J.transpose(1, 2) @ J; g = J.transpose(1, 2) @ r[..., None]; dg = torch.clamp(torch.diagonal(A, dim1=1, dim2=2), min=1e-9)
        A = A + lam[:, None, None] * torch.diag_embed(dg) + 1e-12 * torch.eye(D)
        st, info = torch.linalg.solve_ex(A, -g); st = torch.where((info == 0)[:, None], st[..., 0], torch.zeros_like(X))
        lim = 0.2 * torch.clamp(X.abs(), min=0.02); Xn = X + torch.clamp(st, -lim, lim)
        rn = f(Xn, G, S); cn = (rn ** 2).sum(1); better = torch.isfinite(cn) & (cn < cost)
        X = torch.where(better[:, None], Xn, X); r = torch.where(better[:, None], rn, r); cost = torch.where(better, cn, cost)
        lam = torch.clamp(torch.where(better, lam * 0.3, lam * 10), 1e-9, 1e9)
    return X, c0, cost


def preopt(N, X, G, T, S, cfg=None):
    """Pre-optimise designs of the N-element model (bar as set on models.get(N)). Returns X (canonical), the cost
    before and after (numpy), in input order."""
    cfg = dict(CFG, **(cfg or {})); M = models.get(N); T = np.asarray(T)
    Xt = TG.T(np.asarray(X, float), TG.DT); Gt = TG.T(np.asarray(G), torch.long); St = TG.T(np.asarray(S, float), TG.DT)
    Xo = np.array(X, float); c0 = np.zeros(len(T)); c1 = np.zeros(len(T))
    for t in np.unique(T):
        i = np.flatnonzero(T == t); it = torch.as_tensor(i); x, a, b = _lm(M, Xt[it].clone(), Gt[it], int(t), St[it], cfg)
        Xo[i] = x.cpu().numpy(); c0[i] = a.cpu().numpy(); c1[i] = b.cpu().numpy()
    return M.canon(Xo, T), c0, c1


def third_order(N, X, G, T, S, cfg=None):
    """The aberration residuals alone (B, 11), in units of their tolerances, and the smallest paraxial rule margin (B,)."""
    cfg = dict(CFG, **(cfg or {})); M = models.get(N); T = np.asarray(T)
    Xt = TG.T(np.asarray(X, float), TG.DT); Gt = TG.T(np.asarray(G), torch.long); St = TG.T(np.asarray(S, float), TG.DT)
    ab = np.zeros((len(T), 3 + 4 * len(cfg['fields']))); mm = np.zeros(len(T))
    for t in np.unique(T):
        i = np.flatnonzero(T == t); it = torch.as_tensor(i); _, m, r = _resid_topo(M, Xt[it], Gt[it], int(t), St[it], cfg)
        ab[i] = r.cpu().numpy(); mm[i] = m.cpu().numpy()
    return ab, mm


# ------------------------------------------------------------------------------------------------ real-ray blur stage
# Round B, wide and fast starts. Third order alone is the wrong target there: lenses that pass at 24-28 mm f/2 and 50 mm f/1.4
# keep large third-order errors that cancel the higher orders, and preopt() removes exactly those (benchmark against coding
# agents, 2026-12-22: 36 of 128 raw proposals of the lookjob17 net pass at 24/2 after a real-ray blur stage, 0 of 160 after
# preopt). blur_first() reduces the RMS spot of real rays instead, in d, F and C at six fields, through the bar's vignetted
# pupils on the real stop, with the bar's own geometry margins, distortion and colour limits as soft walls. It starts at half
# the aperture and 0.4 of the field and opens both in six steps (every step is the same problem for an easier spec), because
# many rays of a raw fast start do not pass at all. Layout and glasses stay. The result is a start for criteria.polish.
BLUR = dict(fields=(0.0, 0.3, 0.5, 0.7, 0.85, 1.0), rings=4, arms=7,       # half pupil (mirror symmetry): rings x arms rays per field and colour
            open=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0), field0=0.4,               # aperture of each opening step; field = field0 at the first, 1 at the last
            open_iters=20, iters=60, open_w=0.3, tol=1e-3,                 # LM steps per opening step and at the full spec; weight of the blur while opening; stop when 3 steps gain less
            sig=((0.0, 0.3, 0.7, 1.0), (9.4, 9.4, 14.0, 19.0)),            # RMS spot (um, full frame) that counts 1, by field fraction
            heavy=(1.0, 3.0),                                              # soft weight limit: from this ln(glass mass / a real lens's for the same spec) on, weight per unit
            mpush=0.10, geo=1.5, lim=1.5, aim_iters=4, chunk=int(os.environ.get('LJ_BLUR_CHUNK', 256)), jac=float(os.environ.get('LJ_BLUR_JAC', 6e6)),   # chunk: designs of a layout at a time; jac: variants x MTF rays per pass of a Jacobian
            con=((15, 0.2, 128), (15, 0.07, 256), (15, 0.02, 1024)), con_bar='lj18bfadi', near=(0.7, -0.3))      # last part, the polish's own targets with the blur kept beside them: (LM steps, weight of the
                                                                           # blur, rays per MTF) of each round; con_bar: judged under this bar (its edge floor from the bar in
                                                                           # force); near: after the first round only designs with this contrast (1 = floor) and margin go on


def _blur_rays(cfg):
    """Pupil points (x >= 0 half), their weights: rings of equal area, arms in the middle of equal angles."""
    a = [(np.sqrt((i + 0.5) / cfg['rings']), -np.pi / 2 + np.pi * (j + 0.5) / cfg['arms']) for i in range(cfg['rings']) for j in range(cfg['arms'])]
    return np.array([r * np.cos(t) for r, t in a]), np.array([r * np.sin(t) for r, t in a])


def _blur_groups(M, S, cfg):
    """Positions on the stop (x, y in units of its radius) per field: the bar's vignetted pupils, linear in field between 0, 0.7 and 1."""
    m7, s7, mc, sc = (v[:, None] for v in M.pupils_of(M.BAR, S[:, 0], S[:, 1])); x, y = (TG.T(v, TG.DT)[None] for v in _blur_rays(cfg)); g = []
    m7, s7, mc, sc = (v.expand(len(S), 1) for v in (m7, s7, mc, sc))
    for f in cfg['fields']:
        m = 1 + f / 0.7 * (m7 - 1) if f <= 0.7 else m7 + (f - 0.7) / 0.3 * (mc - m7); s = 1 + f / 0.7 * (s7 - 1) if f <= 0.7 else s7 + (f - 0.7) / 0.3 * (sc - s7)
        g.append((f, x * s, y * m, 0))
    return g


def _of(grp, i):
    """The groups of designs i only (the beams depend on the focal length and f-number of a design, bar key vig_long)."""
    return [(f, x[i] if x.shape[0] > 1 else x, y[i] if y.shape[0] > 1 else y, w) for f, x, y, w in grp]


def _blur_aim(M, X, G, t, S, grp, cfg, q0=None):
    """Entrance-pupil points (B, R) x 2 of the blur rays, aimed at the real stop (bars with `aim`; else the paraxial pupil).
    q0: the points of a lens next to each design, the aiming starts there."""
    curv, thick, n, stop, _ = M.build(X, G, t); B = len(X); x, y, fr, w, _ = M.side_by_side(grp, B)
    if not M.BAR.get('aim'): return x, y
    zep = M.entrance_pupil(curv, thick, n, stop); aim = M.stop_aimer(curv, thick, n, stop, zep, S[:, 1], S[:, 2], None, dict(M.BAR['aim'], iters=cfg['aim_iters']))[1]
    wd = M.BAR['aim'].get('wide'); reach = torch.where(S[:, 2:3] > wd[0], wd[2], 2.0) if wd else 2.0
    qx, qy, _, _ = aim(fr, x, y, w, q0=q0); bad = ~(torch.isfinite(qx) & torch.isfinite(qy)) | (torch.hypot(qx, qy) > reach)      # an aiming that ran away: the paraxial point
    return torch.where(bad, x, qx), torch.where(bad, y, qy)


# ln(glass mass in g) of the 238 real lenses: a + b ln f + c ln(f / f-number) + d ln tan(half field) + e N (sd 0.59; same fit as the
# mass filter of the bank (not included), which drops designs 1.479 above it). Without a limit here the blur stage
# finds 24-28 mm f/2.8 lenses of 200-390 g, 70 mm wide.
MASS_FIT = (-4.624, 0.782, 1.369, 0.610, 0.242)
_RHO = {}


def mass_residual(o, G, S, N):
    """ln(glass mass) above the real lenses' fit (B,), differentiable; o: output of model._eval_topo. Elements run to their
    mounting radius (the larger clear radius of the two sides; a side is flat beyond its own clear radius)."""
    if TG.CAT[0]['name'] not in _RHO:
        import json, os
        _RHO.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'glass_density.json'))))
    rho = TG.T([_RHO[g['name']] for g in TG.CAT], TG.DT)[G]; f = S[:, 0]; k = 32; x = (torch.arange(k) + 0.5) / k                    # midpoints in r^2: equal areas
    c1, c2, t, h1, h2 = o['el_c1'], o['el_c2'], o['el_t'], o['el_h1'], o['el_h2']; R = torch.maximum(h1, h2); r = R[..., None] * torch.sqrt(x)
    def sag(c, h):
        q = torch.minimum(r, h[..., None]); c = c[..., None]; return c * q * q / (1 + torch.sqrt(torch.clamp(1 - (c * q) ** 2, min=1e-6)))
    v = np.pi * R ** 2 * torch.clamp(t[..., None] - sag(c1, h1) + sag(c2, h2), min=0).mean(-1); m = (v * rho).sum(1) * (f / 10) ** 3               # cm3 x g/cm3
    a, b, c, d, e = MASS_FIT
    return torch.log(torch.clamp(m, min=1e-6)) - (a + b * torch.log(f) + c * torch.log(f / S[:, 1]) + d * torch.log(torch.tan(torch.deg2rad(S[:, 2]))) + e * N)


def _blur_resid(M, X, G, t, S, q, aim0, w_blur, grp, cfg, keep=False, con=None):
    """Residuals (B, R). q: pupil points from _blur_aim, held fixed while a step is worked out; aim0: aiming state of the
    geometry rays (model._eval_topo). con: the criteria module of this element count, then the polish's own residuals (contrast
    past the floors, rules) stand beside the blur in place of the walls below. keep=True: also (aiming state, RMS spot per field
    in um, smallest margin, meets the bar, meets the pushed targets)."""
    BR = M.BAR; B = len(X); curv, thick, n, stop, f0 = M.build(X, G, t); zep = M.entrance_pupil(curv, thick, n, stop); fmm, fno, hf = S[:, 0], S[:, 1], S[:, 2]
    F = len(grp); K = q[0].shape[1] // F; fr = TG.T(np.repeat([g[0] for g in grp], K), TG.DT).repeat(3); wl = torch.arange(3).repeat_interleave(F * K)
    O, Dd = TG.launch(zep, fno, hf[:, None] * fr, q[0].repeat(1, 3), q[1].repeat(1, 3)); P, Dd, ok, _, fail = _trace(curv, thick, n, O, Dd, wl, return_fail=True, heights=None)
    W = TG.T(BR.get('wl_w') or (1.0, 1.0, 1.0), TG.DT); W = (W / W.sum())[None, :, None, None] / K                               # weight per ray
    p = P[..., :2].reshape(B, 3, F, K, 2); u = (Dd[..., :2] / Dd[..., 2:3]).reshape(B, 3, F, K, 2); W = W[..., None]
    p = torch.nan_to_num(p, nan=1.0, posinf=1.0, neginf=-1.0); u = torch.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
    mid = lambda v: torch.stack([torch.zeros(B, F), (v[..., 1] * W[..., 0]).sum((1, 3))], -1)[:, None, :, None]                                       # centroid: x is 0 by symmetry
    p = p - mid(p); u = u - mid(u); um = fmm * 1000 * 21.63 / (fmm * torch.tan(torch.deg2rad(hf)))                                                 # um on a full-frame image
    sig = TG.T(np.interp([g[0] for g in grp], *cfg['sig']), TG.DT); ws = W / sig[None, None, :, None, None] ** 2
    dz = -(ws * p * u).sum((1, 2, 3, 4)) / torch.clamp((ws * u * u).sum((1, 2, 3, 4)), min=1e-12)                                                   # best common focus of all fields
    e = torch.clamp((p + dz[:, None, None, None, None] * u) * um[:, None, None, None, None], -3e3, 3e3); R = [(e * torch.sqrt(ws) * w_blur).reshape(B, -1)]
    o = M._eval_topo(X, G, t, S, mtf=con is not None, aim0=aim0, keep_aim=keep and bool(BR.get('aim'))); acc = done = torch.zeros(B, dtype=torch.bool)
    mr = torch.nan_to_num(mass_residual(o, G, S, G.shape[1]), nan=5.0, posinf=5.0, neginf=0.0) - cfg['heavy'][0]; hv = (torch.clamp(mr, 0, 5) * cfg['heavy'][1])[:, None]
    if con is not None:
        rc, done = con._parts(o, con.FLOOR_STRICT, con.PUSH, None, None); done = done & (mr <= 0); R = torch.clamp(torch.cat([R[0], hv, rc], 1), -1e3, 1e3)
        if not keep: return R
        return R, o.get('aim_q'), torch.sqrt((W * e * e).sum((1, 3, 4))), o['margins'].min(1).values, con._parts(o, con.FLOOR_STRICT, None, None, None)[1], done
    ls, ds = M.colour_dist_scale(o) if BR.get('cells') else (torch.ones(B), torch.ones(B)); dl = BR['dist']['strict'] * ds; cl = BR['lat']['strict'] * ls; L = cfg['lim']
    big = lambda v: torch.nan_to_num(v, nan=10.0, posinf=10.0, neginf=-10.0)
    R += [torch.nan_to_num(torch.clamp(cfg['mpush'] - o['margins'], min=0) / 0.1, nan=10.0, posinf=10.0) * cfg['geo'],
          (torch.clamp(big(o['desc'][:, 5]).abs() - 0.8 * dl, min=0) / (0.2 * dl) * L)[:, None], torch.clamp(big(o['lat_colour_um']) - 0.8 * cl[:, None], min=0) / (0.2 * cl[:, None]) * L,
          (torch.nan_to_num(o['ray_fail'], nan=10.0, posinf=10.0) + torch.nan_to_num(fail, nan=1.0, posinf=1.0).sum(1) / K)[:, None] * 30.0]
    if BR.get('ax_um') is not None: ca = BR['ax_um']['strict']; R.append(torch.clamp(big(o['axial_colour_um']) - 0.8 * ca, min=0)[:, None] / (0.2 * ca) * L)
    if BR.get('mfg'): R.append(M._MF.soft(o, BR['mfg']))
    if BR.get('el_cap'): R.append(M.form_parts(o, BR) * cfg['geo'])                   # lj19: per-element thickness and length
    R = torch.clamp(torch.nan_to_num(torch.cat(R + [hv], 1), nan=1e3, posinf=1e3, neginf=-1e3), -1e3, 1e3)
    if not keep: return R
    return R, o.get('aim_q'), torch.sqrt((W * e * e).sum((1, 3, 4))), o['margins'].min(1).values, acc, done


def _blur_lm(M, X, G, t, S, w_blur, iters, grp, cfg, con=None):
    """Levenberg-Marquardt over designs of one layout. The pupil points are held fixed inside a Jacobian and follow the lens
    with every trial step. A design whose step was rejected keeps its Jacobian; one that gains less than tol three times running
    is finished."""
    B, D = X.shape; lam = torch.full((B,), 1e-2); stall = torch.zeros(B, dtype=torch.long); q = [v.clone() for v in _blur_aim(M, X, G, t, S, grp, cfg)]
    r, aq, rms, mg, acc, done = _blur_resid(M, X, G, t, S, q, None, w_blur, grp, cfg, keep=True, con=con); cost = (r ** 2).sum(1); J = torch.zeros(B, r.shape[1], D); have = torch.zeros(B, dtype=torch.bool)
    for _ in range(iters):
        a = torch.nonzero((stall < 3) & ~done)[:, 0]
        if not len(a): break
        m = a[~have[a]]
        for m in m.split(max(1, int(cfg['jac'] // (D * (M.BAR.get('nray', 64) if con is not None else 64))))) if len(m) else ():          # in passes that fit the GPU
            h = 1e-7 * torch.clamp(X[m].abs(), min=1e-2); Xp = X[m][None] + torch.eye(D)[:, None, :] * h.T[:, :, None]
            rp = _blur_resid(M, Xp.reshape(-1, D), G[m].repeat(D, 1), t, S[m].repeat(D, 1), [v[m].repeat(D, 1) for v in q], None if aq is None else aq[m].repeat(D, 1, 1), w_blur, grp, cfg, con=con)
            J[m] = torch.nan_to_num((rp.reshape(D, len(m), -1) - r[m][None]) / h.T[:, :, None], nan=0.0, posinf=0.0, neginf=0.0).permute(1, 2, 0); have[m] = True
        Ja, Xa = J[a], X[a]; A = Ja.transpose(1, 2) @ Ja; g = Ja.transpose(1, 2) @ r[a][..., None]; dg = torch.clamp(torch.diagonal(A, dim1=1, dim2=2), min=1e-9)
        st, info = torch.linalg.solve_ex(A + lam[a][:, None, None] * torch.diag_embed(dg) + 1e-12 * torch.eye(D), -g); st = torch.where((info == 0)[:, None], st[..., 0], torch.zeros_like(Xa))
        lim = 0.2 * torch.clamp(Xa.abs(), min=0.02); Xn = Xa + torch.clamp(st, -lim, lim); qn = _blur_aim(M, Xn, G[a], t, S[a], _of(grp, a), cfg, q0=[v[a] for v in q])
        rn, an, en, mn, cc, dn = _blur_resid(M, Xn, G[a], t, S[a], qn, None if aq is None else aq[a], w_blur, grp, cfg, keep=True, con=con); cn = (rn ** 2).sum(1)
        better = torch.isfinite(cn) & (cn < cost[a]) & (cc | ~acc[a]); k = a[better]; gain = torch.where(better, (cost[a] - cn) / cost[a], torch.zeros_like(cn))
        stall[a] = torch.where(better & (gain >= cfg['tol']), 0, stall[a] + better.long()); lam[a] = torch.where(better, lam[a] * 0.3, lam[a] * 10); stall[a[lam[a] > 1e8]] = 3
        X[k], r[k], cost[k], rms[k], mg[k], acc[k], done[k], q[0][k], q[1][k] = Xn[better], rn[better], cn[better], en[better], mn[better], cc[better], dn[better], qn[0][better], qn[1][better]; have[k] = False
        if aq is not None: aq[k] = an[better]
    return X, cost, rms, mg


def _blur_near(M, C, X, G, t, S, near):
    """Which designs are worth the slow rounds: all rays pass, contrast >= near[0] x the floors, margins >= near[1]."""
    o = M._eval_topo(X, G, t, S); f = M.mtf_floors(o, C.limits(C.FLOOR_STRICT)[0]) if M.BAR.get('cells') else C.limits(C.FLOOR_STRICT)[0]
    return torch.nonzero(o['rays_ok'] & (torch.nan_to_num(M.mtf_score(o), nan=0.0) >= near[0] * f).all(1) & (o['margins'].min(1).values >= near[1]))[:, 0]


def blur_first(N, X, G, T, S, cfg=None):
    """Real-ray blur stage (see above) for designs of the N-element model, bar as set on models.get(N); same arguments as
    preopt(). Returns X (canonical) and info: cost, rms_um (B, fields) and margin (smallest rule margin) at the full spec."""
    cfg = dict(BLUR, **(cfg or {})); M = models.get(N); T = np.asarray(T); Xo = np.array(X, float); info = dict(cost=np.zeros(len(T)), rms_um=np.zeros((len(T), len(cfg['fields']))), margin=np.zeros(len(T)))
    Xt = TG.T(np.asarray(X, float), TG.DT); Gt = TG.T(np.asarray(G), torch.long); St = TG.T(np.asarray(S, float), TG.DT); ab = getattr(M, 'ABERR_ON', None); M.ABERR_ON = False
    try:
        for t in np.unique(T):
            for j in np.array_split(np.flatnonzero(T == t), int(np.ceil((T == t).sum() / cfg['chunk']))):
                it = TG.T(j, torch.long); x, g, s = Xt[it].clone(), Gt[it], St[it]; grp = _blur_groups(M, s, cfg)
                for a in cfg['open']:
                    e = s.clone(); e[:, 1] = s[:, 1] / a; e[:, 2] = s[:, 2] * (cfg['field0'] + (1 - cfg['field0']) * (a - cfg['open'][0]) / max(1 - cfg['open'][0], 1e-9))
                    x = _blur_lm(M, x, g, int(t), e, cfg['open_w'], cfg['open_iters'], grp, cfg)[0]
                x, c, r, m = _blur_lm(M, x, g, int(t), s, 1.0, cfg['iters'], grp, cfg)
                bar = M.BAR
                try:
                    for i, (k, w, nray) in enumerate(cfg['con']):
                        C = models.criteria(N); M.BAR = dict(M.BARS[bar.get('con_bar') or cfg['con_bar']] if cfg['con_bar'] else bar, edge_k=bar['edge_k'], nray=nray); n = torch.arange(len(j))
                        if i: n = _blur_near(M, C, x, g, int(t), s, cfg['near'])
                        if len(n): x[n], _, r[n], m[n] = _blur_lm(M, x[n], g[n], int(t), s[n], w, k, _of(grp, n), cfg, con=C)
                finally: M.BAR = bar
                Xo[j] = x.cpu().numpy(); info['cost'][j] = c.cpu().numpy(); info['rms_um'][j] = r.cpu().numpy(); info['margin'][j] = m.cpu().numpy()
    finally:
        if ab is not None: M.ABERR_ON = ab
    return M.canon(Xo, T), info
