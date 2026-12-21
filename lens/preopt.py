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
import numpy as np, torch
from lens import glass as TG, models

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
        p7, pc = BR['pupil7'][0], BR['corner'][0]; E, Dm, W, Hr = [], [], [], []
        for frac, pys in ((0.0, [0.0, 0.5, 0.70710678, 0.8660254, 1.0]), (0.7, [0.0, -p7, -p7 / 2, p7 / 2, p7]), (1.0, [0.0, -pc, -pc / 2, pc / 2, pc])):
            O, Dd = TG.launch(zep, fno, hf * frac, [0.0] * len(pys), pys); P_, D_, ok_, H_ = _trace(curv, thick, n, O, Dd, 0); Hr.append(H_)
            yy = P_[..., 1]; mm_ = D_[..., 1] / D_[..., 2]; okc = ok_[:, :1] & ok_[:, 1:]            # first ray of each field: the chief ray
            E.append(torch.where(okc, yy[:, 1:] - yy[:, :1], torch.zeros_like(yy[:, 1:]))); Dm.append(torch.where(okc, mm_[:, 1:] - mm_[:, :1], torch.zeros_like(yy[:, 1:]))); W.append(okc)
        E, Dm, W = torch.cat(E, 1), torch.cat(Dm, 1), torch.cat(W, 1)
        dz = -(E * Dm).sum(1) / torch.clamp((Dm * Dm).sum(1), min=1e-12)                          # least-squares focus shift, all rays
        er = (E + dz[:, None] * Dm) * um[:, None] / cfg['ray_tol_um'] * cfg['ray_w']
        R.append(torch.where(W, er, torch.full_like(er, 3.0 * cfg['ray_w'])))                     # a ray that cannot pass: a fixed cost
    # geometry rules with paraxial apertures (the bar's vignetted pupils), as model._eval_topo
    Ya = torch.stack(Y, 1).abs(); Yb = torch.stack(YB, 1).abs(); p7, pc = BR['pupil7'][0], BR['corner'][0]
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
    mf = BR['manuf']
    for j, s in enumerate(el):
        mg.append((BR['thick_max_f'] * scl - tk[:, s]) * fm)
        ns_ = n[:, s, 0]; ph = (ns_ - 1) * (c[:, s] - c[:, s + 1]) + (ns_ - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / ns_
        mg.append((torch.sqrt(ph * ph + 1e-12) - M.POWER_MIN) * 20)
        if not (mf.get('front_free') and j == 0): mg.append((mf['steep'] - torch.maximum(c[:, s].abs() * Hh[:, s], c[:, s + 1].abs() * Hh[:, s + 1])) * 10)
        mg.append(tk[:, s] * fm - 2 * torch.maximum(Hh[:, s], Hh[:, s + 1]) * fm / mf['dt'])
    MG = torch.stack(mg, 1); R.append(torch.clamp(cfg['mpush'] - MG, min=0) / 0.1)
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
