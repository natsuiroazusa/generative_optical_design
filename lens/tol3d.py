"""Tolerance sensitivity with decentred and tilted parts: a batched 3D Monte Carlo of the bar's MTF figures.

lens.tolerance perturbs radii and spacings only, because the bar's ray tracer is rotationally symmetric. Here every surface
has a pose of its own, so the errors that dominate a real build can be drawn. One trial = one build of the lens:
  part_decentre   mm      a mounted part (a single element, or a cemented group: glued first, then mounted as one body)
                          sits sideways in its seat: uniform over a disc of this radius
  part_tilt       arcmin  the part is rotated about its centre: uniform over a disc of this radius, any direction
  thickness, air  mm      centre thickness of every element, length of every air space: uniform +-
  index           -       refractive index of every element (same shift at d, F, C): uniform +-
The stop stays where it is. After every trial the image plane is moved to the bar's best axial focus (the one compensator:
focusing). MTF figures, pupils, frequencies and focus rule are the bar's own (model._eval_topo): with zero tolerances the
figures are model.mtf_score() of evaluate(). A build is not symmetric any more, so the field points are taken on both sides
of the axis: 0, +-0.7, +-1.0 of the field. The pupils stay those of the nominal lens.

measure(N, X, G, T, S) -> dict of numpy arrays, one row per design:
  fig0           (6)     nominal figures: axis t, s, 0.7 field t, s, corner t, s
  drop           (3)     mean figure lost over the trials on the axis, at 0.7 field, in the corner (t and s, both sides)
  drop_p90       (3)     as drop, 90th percentile of the trials
  headroom0, headroom_med, headroom_p10   smallest figure / floor: nominal, median and worst tenth of the builds
  yield_         share of the builds that still meet every MTF floor (distortion, colour and geometry are not re-checked)
A measurement for the gate, not a rule (round B plan). Checked once against lenstol.py of the mechanical starter pack, an
independent numpy tracer, on its three lenses (9-10 elements, 28-105 mm): nominal figures within 0.002, and the change of a
figure for every single decentre, tilt, air, thickness and index error within 0.003 (changes up to 0.24). Exact cases:
tests/test_tol3d.py."""
import numpy as np, torch
from lens import glass as TG, models

TOL = dict(part_decentre=0.020, part_tilt=1.0, thickness=0.020, air=0.020, index=0.0005)
FIELDS = (0.0, 0.7, -0.7, 1.0, -1.0)
ZONE = ((0,), (1, 2), (3, 4))                                 # axis, 0.7 field, corner: positions in FIELDS


# ------------------------------------------------------------------------------------------------ geometry of a build
def parts_of(cem, kinds):
    """Mounted parts as (first, last) surface index. cem: cement flags of the layout; kinds: per surface True for the stop."""
    glass = [s for s, st in enumerate(kinds) if not st]; out = []; k = 0; e = 0; N = len(cem) + 1
    while e < N:
        m = 1
        while e + m < N and cem[e + m - 1]: m += 1
        out.append((glass[k], glass[k + m])); k += m + 1; e += m             # m cemented elements have m + 1 surfaces
    return out


def rot(wx, wy):
    """Rotation matrices (..., 3, 3) for the rotation vectors (wx, wy, 0) in radians."""
    a = torch.sqrt(wx * wx + wy * wy); s = torch.where(a > 1e-12, torch.sin(a) / torch.clamp(a, min=1e-12), torch.ones_like(a)); k = torch.where(a > 1e-6, (1 - torch.cos(a)) / torch.clamp(a * a, min=1e-12), torch.full_like(a, 0.5))
    z = torch.zeros_like(a); W = torch.stack([torch.stack([z, z, wy], -1), torch.stack([z, z, -wx], -1), torch.stack([-wy, wx, z], -1)], -2)
    return torch.eye(3) + s[..., None, None] * W + k[..., None, None] * (W @ W)


def draws(rows, K, P, S, seed):
    """Unit random numbers of every design (its own stream, so the batch it runs in does not matter): (B, K, P, 4) part
    decentre and tilt inside the unit disc, (B, K, S) spacings, (B, K, S) indices in +-1."""
    a, b, c = np.zeros((len(rows), K, P, 4)), np.zeros((len(rows), K, S)), np.zeros((len(rows), K, S))
    for i, r in enumerate(rows):
        g = np.random.default_rng([seed, int(r)]); q = np.sqrt(g.random((K, P, 2))); th = 2 * np.pi * g.random((K, P, 2))
        a[i] = np.concatenate([q[..., :1] * np.cos(th[..., :1]), q[..., :1] * np.sin(th[..., :1]), q[..., 1:] * np.cos(th[..., 1:]), q[..., 1:] * np.sin(th[..., 1:])], -1)
        b[i], c[i] = g.uniform(-1, 1, (K, S)), g.uniform(-1, 1, (K, S))
    return TG.T(a, TG.DT), TG.T(b, TG.DT), TG.T(c, TG.DT)


def poses(thick, n, parts, fmm, u, tol):
    """Vertex positions (B, K, S, 3), orientations (B, K, S, 3, 3) and indices (B, K, S, 3) of the builds, in f units."""
    ua, ub, uc = u; B, S = thick.shape; K = ua.shape[1]; mm = (1.0 / fmm)[:, None, None]; glass = (n[:, :, 0] > 1.0)[:, None]
    t = thick[:, None] + ub * mm * torch.where(glass, tol['thickness'], tol['air']); t = t[:, :, :-1]
    z = torch.cat([torch.zeros(B, K, 1), torch.cumsum(t, 2)], 2); pos = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1)
    R = torch.eye(3).expand(B, K, S, 3, 3).clone(); nn = n[:, None] + (uc * tol['index'])[..., None] * glass[..., None]
    for p, (a, b) in enumerate(parts):
        w = ua[:, :, p, 2:] * np.deg2rad(tol['part_tilt'] / 60); Q = rot(w[..., 0], w[..., 1]); piv = (pos[:, :, a] + pos[:, :, b]) / 2
        d = torch.cat([ua[:, :, p, :2] * tol['part_decentre'] * mm, torch.zeros(B, K, 1)], -1)
        for s in range(a, b + 1): pos[:, :, s] = piv + d + (Q @ (pos[:, :, s] - piv)[..., None])[..., 0]; R[:, :, s] = Q
    return pos, R, nn


def trace(curv, pos, R, n, P, D, w, asph=None, newton=6):
    """Real rays through posed surfaces. curv (B, S); pos, R, n as poses(); P, D (B, 1 or K, Q, 3) global start points and
    unit directions; w wavelength. asph (B, S, 2): A4, A6 of a conic-0 even asphere (0 = sphere), sag = sphere + A4 r^4 +
    A6 r^6. Returns P, D after the last surface (global) and the valid mask (B, K, Q)."""
    B, K, S = pos.shape[:3]; Q = P.shape[2]; P, D = P.expand(B, K, Q, 3), D.expand(B, K, Q, 3); ok = torch.ones(B, K, Q, dtype=torch.bool); nb = torch.ones(B, K, 1)
    for s in range(S):
        c = curv[:, s, None, None]; Rm = R[:, :, s]; p0 = pos[:, :, s, None]; p = (P - p0) @ Rm; d = D @ Rm      # global -> the surface's own frame
        b = d[..., 2] - c * (p * d).sum(-1); cc = c * (p * p).sum(-1) - 2 * p[..., 2]; disc = b * b - c * cc; ok = ok & (disc >= 0)
        p = p + (cc / (b + torch.sqrt(torch.clamp(disc, min=0))))[..., None] * d
        if asph is not None and bool((asph[:, s] != 0).any()):
            a4, a6 = asph[:, s, 0, None, None], asph[:, s, 1, None, None]
            for i in range(newton + 1):                                                                       # from the sphere's hit point; the last pass only sets the slope
                r2 = p[..., 0] ** 2 + p[..., 1] ** 2; q = torch.sqrt(torch.clamp(1 - c * c * r2, min=1e-12)); g = c / q + 4 * a4 * r2 + 6 * a6 * r2 * r2
                if i < newton: p = p - ((p[..., 2] - c * r2 / (1 + q) - a4 * r2 ** 2 - a6 * r2 ** 3) / (d[..., 2] - g * (p[..., 0] * d[..., 0] + p[..., 1] * d[..., 1])))[..., None] * d
            N_ = torch.stack([-g * p[..., 0], -g * p[..., 1], torch.ones_like(g)], -1)
        else: N_ = torch.stack([-c * p[..., 0], -c * p[..., 1], 1 - c * p[..., 2]], -1)
        N_ = N_ / N_.norm(dim=-1, keepdim=True); na = n[:, :, s, w, None]; mu = nb / na; ci = (N_ * d).sum(-1); k = 1 - mu * mu * (1 - ci * ci); ok = ok & (k >= 0)
        d = mu[..., None] * d + (torch.sqrt(torch.clamp(k, min=0)) - mu * ci)[..., None] * N_
        P = p @ Rm.transpose(-1, -2) + p0; D = d @ Rm.transpose(-1, -2); nb = na
    return P, D, ok


# ------------------------------------------------------------------------------------------------ MTF figures of the builds
def figures(BR, curv, thick, n, zep, parts, spec, pupils, u, tol, nray, asph=None):
    """(figures (B, K, 5 fields, t / s), focus shift (B, K) in mm) of K builds of B designs with one layout. BR: bar dict."""
    fmm, fno, hf = spec[:, 0], spec[:, 1], spec[:, 2]; pos, R, nn = poses(thick, n, parts, fmm, u, tol); B, K = pos.shape[:2]; fx, fy = TG.fib(nray)
    W = BR.get('wl_w') or (1.0, 1.0, 1.0); wr = torch.cat([torch.full((len(fx),), float(w)) for w in W]); wr = wr / wr.mean(); zi = thick.sum(1)[:, None, None]
    one = torch.ones(B); sc = {0.0: (one, one), 0.7: (pupils[:, 0], pupils[:, 1]), 1.0: (pupils[:, 2], pupils[:, 3])}; res = []
    for fr in FIELDS:
        sy, sx = sc[abs(fr)]; O, Dd = TG.launch(zep, fno, hf * fr, fx[None] * sx[:, None], fy[None] * sy[:, None]); out = []
        for w in (0, 1, 2):
            P, D, ok = trace(curv, pos, R, nn, O[:, None], Dd[:, None], w, asph); sl = D[..., :2] / D[..., 2:3]; out.append((P[..., :2] + (zi - P[..., 2])[..., None] * sl, sl, ok))
        res.append([torch.cat(v, 2) for v in zip(*out)])
    P, sl, ok = res[0]; wk = (torch.where(ok, wr, 0.0) + 1e-30)[..., None]; mean = lambda v: (wk * v).sum(2, keepdim=True) / wk.sum(2, keepdim=True)     # the bar's focus: least squares on the axial rays
    P, sl = torch.where(ok[..., None], P, 0.0), torch.where(ok[..., None], sl, 0.0); p, v = P - mean(P), sl - mean(sl); dz = -(wk * p * v).sum((2, 3)) / torch.clamp((wk * v * v).sum((2, 3)), min=1e-30)
    FR = (TG.N_DIAG / (2 * fmm * torch.tan(torch.deg2rad(hf))))[:, None] * torch.tensor(TG.REL_FREQS)[None]; phi = torch.arccos(torch.clamp(FR * TG.LAM_D_MM * fno[:, None], max=1.0)); dl = 2 / np.pi * (phi - torch.cos(phi) * torch.sin(phi))
    fw = torch.tensor(tuple(BR['mtf_w'])); fig = []
    for P, sl, ok in res:
        wk = torch.where(ok, wr, 0.0); ws = torch.clamp(wk.sum(2, keepdim=True), min=1e-12); q = torch.where(ok[..., None], (P + dz[..., None, None] * sl) * fmm[:, None, None, None], 0.0); q = q - (wk[..., None] * q).sum(2, keepdim=True) / ws[..., None]; m = []
        for ax in (1, 0):
            ph = 2 * np.pi * FR[:, None, None] * q[..., ax:ax + 1]; m.append(torch.sqrt(((wk[..., None] * torch.cos(ph)).sum(2) / ws) ** 2 + ((wk[..., None] * torch.sin(ph)).sum(2) / ws) ** 2) * dl[:, None])
        fig.append((torch.stack(m, 2) * fw).sum(-1))                                                          # (B, K, t / s)
    return torch.stack(fig, 2), dz * fmm[:, None]


def measure(N, X, G, T, S, trials=32, tol=None, seed=0, nray=96, rows=None, chunk=None):
    """The statistics of the module docstring for designs of the N-element model, under the bar set on models.get(N).
    rows: identity of every design for its random stream (default: its position)."""
    tol = dict(TOL, **(tol or {})); M, C = models.get(N), models.criteria(N); T = np.asarray(T); n = len(T); rows = np.arange(n) if rows is None else np.asarray(rows); BR = M.BAR
    X, G, S = TG.T(X, TG.DT), TG.T(G, torch.long), TG.T(S, TG.DT)[:, :5]; chunk = chunk or max(1, (200_000 if TG.DEV != 'cpu' else 20_000) // (trials * nray)); F0, FT, FL, DZ = (np.zeros((n,) + s) for s in ((5, 2), (trials, 5, 2), (6,), (trials,)))
    for t in np.unique(T):
        idx = np.flatnonzero(T == t)
        for j in range(0, len(idx), chunk):
            i = idx[j:j + chunk]; it = torch.as_tensor(i); curv, thick, nn, stop, _ = M.build(X[it], G[it], int(t)); zep = M.entrance_pupil(curv, thick, nn, stop); o = M.evaluate(X[it], G[it], T[i], S[it], mtf=False)
            parts = parts_of(M.TOPOS[t][0], [c is None for c, _, _ in M.LAYOUTS[t][0]]); a = (BR, curv, thick, nn, zep, parts, S[it], o['pupils'])
            zero = tuple(torch.zeros(len(i), 1, *s) for s in ((len(parts), 4), (curv.shape[1],), (curv.shape[1],)))
            F0[i] = figures(*a, zero, tol, nray)[0][:, 0].cpu().numpy(); f, dz = figures(*a, draws(rows[i], trials, len(parts), curv.shape[1], seed), tol, nray); FT[i], DZ[i] = f.cpu().numpy(), dz.cpu().numpy()
            fl = M.mtf_floors(dict(o, mtf=torch.zeros(len(i), 6, 4)), C.FLOOR_STRICT) if BR.get('cells') else C.FLOOR_STRICT.expand(len(i), 6); FL[i] = fl.cpu().numpy()
    F0, FT = np.nan_to_num(F0), np.nan_to_num(FT); FF = FL.reshape(n, 3, 2)[:, [0, 1, 1, 2, 2]]; lost = F0[:, None] - FT; z = np.stack([lost[:, :, list(q)].mean((2, 3)) for q in ZONE], 2); h = (FT / FF[:, None]).min((2, 3))
    return dict(fig0=F0[:, [0, 1, 3]].reshape(n, 6), drop=z.mean(1), drop_p90=np.percentile(z, 90, 1), headroom0=(F0 / FF).min((1, 2)), headroom_med=np.median(h, 1), headroom_p10=np.percentile(h, 10, 1), yield_=(h >= 1).mean(1), refocus_mm=np.abs(DZ).max(1))
