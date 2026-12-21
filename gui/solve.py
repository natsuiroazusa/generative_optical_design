"""Exact (no network) design moves for the GUI, numpy only:

- polish(L): Levenberg-Marquardt on spot size at five fields + construction barriers (real-lens floors), EFL held by
  rescaling; variables: curvatures, air spaces, glass thicknesses, focus.
- spot curves (the owner's two curves per spot): inner = the visible shape (spot rendered with a 3 um Gaussian per ray,
  d:F:C = 2:1:1, contour at 25% of the peak, centred on the brightest point of the symmetry line); outer = the boundary
  (per direction, the 99% quantile of the rays' projection on that direction). Spots of a centred lens are mirror-
  symmetric about the tangential line, so 13 directions over one half describe a curve.
- drag(L, ...): one curve point pulled to a new radius; same glasses and element count; only bends (rim sag), air
  gaps and focus move; Levenberg continuation in steps of at most 30 um (the linear model holds to about 0.03 mm);
  every other curve and handle held softly (locked ones 10x); stops at the change budget (0.2 mm sag / air per
  surface, 0.1 mm refocus) and says how far it got. Design: /mnt/project-files/spot-drag/design_spot_drag.md.
- structure moves (split, remove, cement, uncement, glass swap, add element, nudge) and the tau edit search, which
  composes moves (more and bigger with larger tau), polishes each candidate and ranks them.
"""
import copy, math, time
import numpy as np
import optics as O
import bar17 as B17

# ------------------------------------------------------------------------------------------------ parameters
class Params:
    """Variables of a lens: rim sag change of every glass-air / glass-glass surface (mm at the surface's clear
    aperture), air spaces (mm), optionally glass thicknesses (mm), and focus (mm). EFL held by rescaling."""

    def __init__(self, L0, thick=False, focus=True):
        self.L0 = L0.clone(); H, _ = L0.clear_apertures(); self.Y = np.maximum(H, 1.0)
        S = len(L0.c); self.surf = [s for s in range(S) if s != L0.stop]
        self.air = [s for s in range(S - 1) if L0.n[s, 0] == 1.0 and not self._cem_dummy(s)]
        self.glass = [e['front'] for e in L0.el] if thick else []
        self.focus = focus; self.n = len(self.surf) + len(self.air) + len(self.glass) + int(focus)

    def _cem_dummy(self, s):
        return False

    def apply(self, p):
        L = self.L0.clone(); k = 0
        L.c[self.surf] = L.c[self.surf] + 2 * p[k:k + len(self.surf)] / self.Y[self.surf] ** 2; k += len(self.surf)
        L.d[self.air] = L.d[self.air] + p[k:k + len(self.air)]; k += len(self.air)
        if self.glass: L.d[self.glass] = L.d[self.glass] + p[k:k + len(self.glass)]; k += len(self.glass)
        L.set_efl()
        if self.focus: L.dz = self.L0.dz + p[k]
        return L

    def kinds(self):
        return ['sag'] * len(self.surf) + ['air'] * len(self.air) + ['thick'] * len(self.glass) + ['focus'] * int(self.focus)


# ------------------------------------------------------------------------------------------------ polish
def constraints(L, H=None):
    """Margins (>= 0 is fine), mm or scaled: centre, edge, air, iris room, back focus, thickness cap, td, rim, rays."""
    if H is None: H, ok = L.clear_apertures()
    else: ok = True
    m = []
    geo = O.element_geometry(L, H)
    Dc = np.array([2 * max(H[e['front']], H[e['back']]) for e in L.el]); cf, ef = B17.glass_floors(Dc)   # lj17 floors
    for g, c_, e_ in zip(geo, cf, ef):
        m.append(g['centre'] - c_); m.append(g['edge'] - e_); m.append((35.0 - g['diam'] / max(g['centre'], 1e-3)) * 0.2)
        m.append((0.85 - g['steep']) * 20 if g is not geo[0] else 1.0)
    S = len(L.c)
    for s in range(S - 1):
        if L.n[s, 0] == 1.0 and s not in (L.stop - 1, L.stop):
            h = max(H[s], H[s + 1]); e = L.d[s] + O.sag(L.c[s + 1], min(h, H[s + 1])) - O.sag(L.c[s], min(h, H[s])); m.append(min(L.d[s], e) * 5)
    room = (L.d[L.stop - 1] if L.stop >= 1 else 0.0) + (L.d[L.stop] if L.stop < S - 1 else 0.0)
    need = min(5.8, 0.106 * L.f) * (0.5 if L.stop in (0, S - 1) else 1.0); m.append(room - need)
    for s in (L.stop - 1, L.stop):                                  # glass may not cross the iris plane at the stop opening
        if 0 <= s < S - 1 and L.n[s, 0] == 1.0:
            hi = H[L.stop]; m.append((L.d[s] + O.sag(L.c[s + 1], hi) - O.sag(L.c[s], hi)) * 5)
    m.append(L.d[-1] - L.bf_min - 0.05)                           # paraxial back focus, as the bar judges it
    if L.bf_max is not None: m.append(L.bf_max - 0.05 - L.d[-1])
    cap = 0.25 * max(L.f, 47.6); m += [cap - g['centre'] for g in geo]
    fm = O.form_measures(L); lim = O.FORM_LIMITS[O.fno_bin(L.fno)]
    m += list((lim['td'] - fm['td']) * 50)
    if L.f <= 35.0: m += list((0.8 - fm['rim']) * 20)
    f17 = B17.form_numbers(L, H); m.append((f17['depth_lim'] - f17['depth']) * 20); m += list((f17['bend_lim'] - f17['bend']) * 0.5)
    m.append(0.0 if ok else -10.0)
    m.append((0.95 - (H * np.abs(L.c)).max()) * 20)
    return np.array(m, float)


PQ = [0.0, 0.35, 0.5, 0.7, 0.9, 1.0]                            # polish fields (fraction of the half field)
PW = [1.5, 0.8, 1.0, 1.0, 1.0, 0.9]
MW = np.array([O.MTF_W[k] for k in O.MTF_FREQS])


def floor_at(q, L=None):
    """(t, s) good floor at field fraction q: lj17 (eased corner sagittal in fast wide cells, 0.9 field between)."""
    if L is not None: return np.array(B17.floor_curve(L, q))
    v = float(np.interp(q, [0, 0.7, 1], [O.MTF_FLOOR_GOOD[0.0], O.MTF_FLOOR_GOOD[0.7], O.MTF_FLOOR_GOOD[1.0]])); return np.array([v, v])


def colour(L):
    """Axial colour blur (um, focus spread of d/F/C over the f-number) and corner lateral colour (um, full-frame scale)."""
    _, b0 = L.efl_bfl(0); _, b1 = L.efl_bfl(1); _, b2 = L.efl_bfl(2); ax = (max(b0, b1, b2) - min(b0, b1, b2)) / L.fno * 1000
    dz0 = L.dz; L.dz = 0.0; yF, _ = L.chief(1.0, 1); yC, _ = L.chief(1.0, 2); L.dz = dz0; ideal = L.f * math.tan(math.radians(L.hf))
    return ax, abs(yF - yC) * 1000 * O.FF_HALF_DIAG / ideal


def merit_res(L, nray=192, dist0=None, col0=None):
    """Residual vector of the polish: the bar's weighted MTF figure (10/20/40 lp/mm, d/F/C) at six fields, tangential and
    sagittal: (1 - figure) everywhere plus a stiff term below the good floor interpolated over the field (an even field,
    as the #13 study); a distortion hold; construction barriers (real-lens floors)."""
    r = []
    for q, fw in zip(PQ, PW):
        M = L.mtf_at(q, nray)
        if not np.all(np.isfinite(M)): r += [10.0, 10.0, 10.0, 10.0]; continue
        fig = (M * MW[None]).sum(1) / floor_at(q, L)              # in units of the good floor (headroom)
        r += list(np.clip(2.5 - fig, 0, None) * fw * 0.5) + list(np.clip(1.25 - fig, 0, None) * 25)
        if q >= B17.FIELD9:                                       # lj17: 20 lp/mm alone at 0.9 field and corner
            r += list(np.clip(B17.MTF20['good'] * 1.3 - M[:, O.MTF_FREQS.index(20.0)], 0, None) * 40)
    if dist0 is not None:
        dz0 = L.dz; L.dz = 0.0; y1, _ = L.chief(1.0); L.dz = dz0; ideal = L.f * math.tan(math.radians(L.hf)); r.append(((y1 - ideal) / ideal * 100 - dist0) * 0.5)
    if col0 is not None:                                          # colour may improve but not get worse than at the start
        ax, lat = colour(L); r.append(max(0.0, ax - max(col0[0], 20.0)) / 8.0); r.append(max(0.0, lat - max(col0[1], 3.0)) / 2.0)
    H, ok = L.clear_apertures()
    r.append(0.0 if ok else 100.0)
    m = constraints(L, H); r += list(np.clip(-m, 0, None) * 100 + np.clip(0.2 - m, 0, None) * 2)
    return np.array(r, float)


def lm(fun, n, p0=None, iters=25, lam=1e-2, h=1e-5, step_max=None, progress=None, stop=None):
    p = np.zeros(n) if p0 is None else p0.copy(); r = fun(p); cost = float(r @ r); hist = [cost]
    for it in range(iters):
        if stop is not None and stop(): break
        J = np.zeros((len(r), n))
        for i in range(n):
            e = np.zeros(n); e[i] = h; ri = fun(p + e)
            if len(ri) != len(r): ri = np.resize(ri, len(r))
            J[:, i] = (ri - r) / h
        A = J.T @ J; g = J.T @ r; improved = False
        for _ in range(8):
            dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            if step_max is not None and np.abs(dp).max() > step_max: dp *= step_max / np.abs(dp).max()
            rn = fun(p + dp)
            if len(rn) == len(r) and float(rn @ rn) < cost:
                p = p + dp; r = rn; cost = float(r @ r); lam = max(lam / 3, 1e-7); improved = True; break
            lam *= 4
        hist.append(cost)
        if progress: progress(it + 1, iters, cost)
        if not improved or (len(hist) > 3 and hist[-4] - cost < 1e-4 * hist[-4]): break
    return p, cost, hist


def polish(L, iters=25, thick=True, progress=None, hold_distortion=True, stop=None, rescue=True):
    """Exact local polish (same glasses and layout). Returns the polished lens and a log dict."""
    L = L.clone(); y1, _ = L.chief(1.0); L.refocus(); ideal = L.f * math.tan(math.radians(L.hf))
    d0 = (y1 - ideal) / ideal * 100 if hold_distortion else None
    d0 = None if d0 is None else float(np.clip(d0, -2.0, 2.0))
    P = Params(L, thick=thick); c0 = colour(L)
    def fun(p):
        try:
            return merit_res(P.apply(p), dist0=d0, col0=c0)
        except Exception:
            return np.full(64, 1e3)
    r0 = fun(np.zeros(P.n)); p0 = None; rescued = False
    h_start = float(metrics_quick(L)) if rescue else 1.0
    if rescue and h_start < 0.15:
        # far from good, the MTF is ~0 everywhere and has no slope to follow (the polish sat on the floor after a glass
        # swap, 2026-12-18): first pull the spots in (rms ray scatter, which always has a slope), then the MTF polish
        def fun_rms(q):
            try:
                return rms_res(P.apply(q))
            except Exception:
                return np.full(64, 1e3)
        p0, _, _ = lm(fun_rms, P.n, iters=max(15, iters), step_max=1.0, stop=stop); rescued = True
        if float(metrics_quick(P.apply(p0))) < h_start: p0 = None; rescued = False      # keep only if it helped
    p, cost, hist = lm(fun, P.n, p0=p0, iters=iters, step_max=1.0, progress=progress, stop=stop)
    L2 = P.apply(p); L2.refocus()
    return L2, dict(cost0=float(r0 @ r0), cost=cost, iters=len(hist) - 1, rescued=rescued)


def metrics_quick(L):
    """lj17-style MTF headroom at 96 rays (for deciding whether a lens needs the spot-size rescue first)."""
    try:
        L2 = L.clone(); L2.refocus(96); return O.metrics(L2, 96)['mtf_headroom']
    except Exception:
        return 0.0


def rms_res(L, nray=64):
    """Rescue residuals: every ray's distance from its field's weighted centroid (in 10 um units, d/F/C weighted) at the
    bar's fields, plus the same construction barriers as the polish."""
    r = []; L.refocus(nray)
    for q in PQ:
        P, D, ok, w, wt = L.bundle(q, nray); wk = np.where(ok, O.WW[w], 0.0)
        if wk.sum() <= 0 or not np.all(np.isfinite(P[ok])): r += [10.0] * (2 * len(w)); continue
        Q = np.where(ok[:, None], P[:, :2], 0.0); Q = Q - (wk[:, None] * Q).sum(0) / wk.sum()
        r += list((Q * np.sqrt(wk / wk.sum())[:, None]).ravel() * 100.0)
    H, ok = L.clear_apertures(); r.append(0.0 if ok else 100.0)
    m = constraints(L, H); r += list(np.clip(-m, 0, None) * 100 + np.clip(0.2 - m, 0, None) * 2)
    return np.array(r, float)


# ------------------------------------------------------------------------------------------------ spot curves
NDIR = 13
THETA = np.linspace(-np.pi / 2, np.pi / 2, NDIR)                  # from straight down (-y) through +x to straight up (+y)
U = np.stack([np.cos(THETA), np.sin(THETA)], -1)
SIG = 3.0                                                         # um, render kernel
HN = ['cx', 'cy', 'sig_t', 'sig_s', 'skew_t', 'core', 'colour_xy', 'colour_size']
TOLH = np.array([2.0, 20.0, 2.0, 2.0, 3.0, 0.03, 1.5, 2.0])
PRIO = np.array([1, 1, 3, 3, 4, 6, 2, 5])
LOCK_HANDLES = {'spherical': ['core'], 'axial colour': ['colour_size'], 'coma': ['skew_t'], 'astigmatism': ['sig_t', 'sig_s'],
                'lateral colour': ['colour_xy'], 'distortion': ['cy']}


def _density(px, py, X, Y, Wt):
    d2 = (px[:, None] - X[None]) ** 2 + (py[:, None] - Y[None]) ** 2
    return (np.exp(-d2 / (2 * SIG * SIG)) * Wt[None]).sum(1)


def spot_curves(x, y, w, rot=False):
    """Curves of one spot (x, y in um relative to the ideal image point, w wavelength index): centre on the symmetry
    line, inner radii (visible shape), outer radii (boundary), both per direction THETA; plus the 8 handles.
    rot (the axis spot; owner 2026-12-17): central symmetry instead of mirror symmetry: the rays are averaged over
    rotations about the axis point, both curves are circles (one radius each) and the boundary is the 99% radius."""
    Wt = O.WW[w].astype(float); Wt = Wt / Wt.sum()
    if rot:
        return _spot_curves_rot(x, y, w, Wt)
    # mirror symmetry: use the rays and their mirror images (x -> -x), half weight each, so the curves are exactly symmetric
    X = np.concatenate([x, -x]); Y = np.concatenate([y, y]); W2 = np.concatenate([Wt, Wt]) / 2
    ylo, yhi = np.quantile(y, 0.005), np.quantile(y, 0.995); ys = np.linspace(ylo - 2, yhi + 2, 41)
    dens = _density(np.zeros_like(ys), ys, X, Y, W2); j = int(dens.argmax())
    if 0 < j < len(ys) - 1:                                       # parabolic refinement of the peak
        a, b, c = dens[j - 1], dens[j], dens[j + 1]; den = a - 2 * b + c; off = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        yc = ys[j] + np.clip(off, -1, 1) * (ys[1] - ys[0])
    else: yc = ys[j]
    peak = float(_density(np.array([0.0]), np.array([yc]), X, Y, W2)[0])
    # outer: 99% quantile of projections on each direction, measured from the centre
    proj = (X[:, None] - 0.0) * U[None, :, 0] + (Y[:, None] - yc) * U[None, :, 1]
    # smooth quantile: each ray's projection blurred by the render kernel (logistic CDF), so the boundary moves smoothly
    # with the lens (a hard 99% quantile of a few hundred rays jumps from ray to ray and stalls the drag solver)
    lo = proj.min(0) - 3 * SIG; hi = proj.max(0) + 3 * SIG
    for _ in range(26):
        mid = (lo + hi) / 2; cdf = (W2[:, None] / (1 + np.exp(-1.702 * (mid[None] - proj) / SIG))).sum(0)
        below = cdf < 0.99; lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
    outer = (lo + hi) / 2
    outer = np.maximum(outer, 0.5)
    # inner ("visible shape"): the region holding the densest 80% of the light, as its outermost crossing along each
    # direction. (Was: first crossing of 25% of the peak, which kept only the core and dropped thin flares and the
    # "wing" of a sagittal coma fan; person 2026-12-18.)
    Dr = _density(X, Y, X, Y, W2); o = np.argsort(-Dr); cw = np.cumsum(W2[o]); thr = float(Dr[o][min(np.searchsorted(cw, 0.8), len(o) - 1)])
    thr = min(thr, 0.5 * peak)
    rmax = float(outer.max()) * 1.3 + 3 * SIG; rs = np.linspace(0, rmax, 48); inner = np.zeros(NDIR)
    PX = (rs[None, :] * U[:, 0:1]).ravel(); PY = (yc + rs[None, :] * U[:, 1:2]).ravel()
    D = _density(PX, PY, X, Y, W2).reshape(NDIR, len(rs))
    for k in range(NDIR):
        above = np.flatnonzero(D[k] >= thr)
        if len(above) == 0: inner[k] = 0.0; continue
        i = above[-1]
        if i == len(rs) - 1: inner[k] = rmax; continue
        a, b = D[k, i], D[k, i + 1]; inner[k] = rs[i] + (a - thr) / max(a - b, 1e-12) * (rs[i + 1] - rs[i])
    inner = np.minimum(inner, outer)
    # handles (as the prototype): centroid x, centroid y offset, rms t / s, tangential skew, core, F-C centroid, F-C size
    cx = (Wt * x).sum(); cy = (Wt * y).sum(); dx = x - cx; dy = y - cy; rr = np.sqrt(dx ** 2 + dy ** 2); rms = np.sqrt((Wt * rr ** 2).sum()) + 1e-9
    core = (Wt / (1 + np.exp((rr - 0.5 * rms) / (0.05 * rms)))).sum()
    def sz(k):
        m = w == k
        return np.sqrt(((x[m] - x[m].mean()) ** 2 + (y[m] - y[m].mean()) ** 2).mean()) if m.any() else 0.0
    yF = y[w == 1].mean() if (w == 1).any() else 0.0; yC = y[w == 2].mean() if (w == 2).any() else 0.0
    hd = np.array([cx, cy, np.sqrt((Wt * dy ** 2).sum()), np.sqrt((Wt * dx ** 2).sum()), np.cbrt((Wt * dy ** 3).sum()), core, yF - yC, sz(1) - sz(2)])
    return dict(yc=float(yc), inner=inner, outer=outer, handles=hd, peak=peak)


NROT = 8


def _handles(x, y, w, Wt):
    cx = (Wt * x).sum(); cy = (Wt * y).sum(); dx = x - cx; dy = y - cy; rr = np.sqrt(dx ** 2 + dy ** 2); rms = np.sqrt((Wt * rr ** 2).sum()) + 1e-9
    core = (Wt / (1 + np.exp((rr - 0.5 * rms) / (0.05 * rms)))).sum()
    def sz(k):
        m = w == k
        return np.sqrt(((x[m] - x[m].mean()) ** 2 + (y[m] - y[m].mean()) ** 2).mean()) if m.any() else 0.0
    yF = y[w == 1].mean() if (w == 1).any() else 0.0; yC = y[w == 2].mean() if (w == 2).any() else 0.0
    return np.array([cx, cy, np.sqrt((Wt * dy ** 2).sum()), np.sqrt((Wt * dx ** 2).sum()), np.cbrt((Wt * dy ** 3).sum()), core, yF - yC, sz(1) - sz(2)])


def _spot_curves_rot(x, y, w, Wt):
    """Axis spot: rotationally averaged density (NROT rotations), circles centred on the axis image point."""
    r = np.hypot(x, y); a = np.arange(NROT) * 2 * np.pi / NROT
    X = (r[:, None] * np.cos(np.arctan2(y, x)[:, None] + a[None])).ravel(); Y = (r[:, None] * np.sin(np.arctan2(y, x)[:, None] + a[None])).ravel()
    W2 = np.repeat(Wt, NROT) / NROT
    lo = np.array([0.0]); hi = np.array([r.max() + 3 * SIG])       # outer: smooth 99% radius (logistic CDF per ray)
    for _ in range(26):
        mid = (lo + hi) / 2; cdf = (Wt / (1 + np.exp(-1.702 * (mid - r) / SIG))).sum()
        below = cdf < 0.99; lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
    R99 = float(max((lo + hi)[0] / 2, 0.5))
    rs = np.linspace(0, R99 * 1.3 + 3 * SIG, 48); D = _density(rs, np.zeros_like(rs), X, Y, W2); peak = float(D.max()); thr = 0.25 * peak
    j0 = int(D.argmax()); below = np.flatnonzero(D[j0:] < thr)
    if len(below) == 0: Rin = rs[-1]
    else:
        i = j0 + below[0]; a_, b_ = D[i - 1], D[i]; Rin = rs[i - 1] + (a_ - thr) / (a_ - b_) * (rs[i] - rs[i - 1])
    return dict(yc=0.0, inner=np.full(NDIR, float(Rin)), outer=np.full(NDIR, R99), handles=_handles(x, y, w, Wt), peak=peak, rot=True)


def features(L, nray=200):
    out = []
    for q in O.FIELDS:
        x, y, w, ok, y0 = L.spot(q, nray)
        if ok.mean() < 0.8: raise RuntimeError('rays fail')
        out.append(spot_curves(x[ok], y[ok], w[ok], rot=(q == 0.0)))
    return out


def curves_json(F):
    return [dict(yc=f['yc'], inner=np.round(f['inner'], 2).tolist(), outer=np.round(f['outer'], 2).tolist(), rot=bool(f.get('rot')),
                 handles=dict(zip(HN, np.round(f['handles'], 3).tolist()))) for f in F]


def _vec(F):
    return np.concatenate([np.concatenate([f['inner'], f['outer'], f['handles']]) for f in F])


def _feat_cons(args):
    """Worker: feature vector and construction margins of Params P at p (for a parallel Jacobian)."""
    P, p, nray = args
    try:
        Lx = P.apply(p); return _vec(features(Lx, nray)), constraints(Lx)
    except Exception:
        return None


def drag(L, field, curve, k, r_target, follow=True, locks=('axial colour', 'distortion'), budget=0.2, focus_budget=0.1,
         step=0.03, max_steps=20, progress=None, stop=None, nray=160, mapper=None, hold=1.0):
    """Pull curve point (field index, 'inner' | 'outer', direction k) to radius r_target (um). Returns the new lens and a
    log with the reached fraction and why it stopped."""
    t0 = time.time(); L = L.clone(); P = Params(L, thick=False); nf = len(O.FIELDS); per = 2 * NDIR + len(HN)
    F0 = features(L, nray); v0 = _vec(F0); r0 = (F0[field][curve][k]); delta = r_target - r0
    # targets: the dragged point and its neighbours along the curve (Gaussian over direction), and, with follow, the same
    # relative change at neighbouring fields (Gaussian over field, 0.15 of the full field)
    tgt_idx, tgt_val, tgt_w = [], [], []
    off = 0 if curve == 'inner' else NDIR
    for fi, q in enumerate(O.FIELDS):
        gf = 1.0 if fi == field else (math.exp(-0.5 * ((q - O.FIELDS[field]) / 0.15) ** 2) if follow else 0.0)
        if gf < 0.05: continue
        for kk in range(NDIR):
            gk = 1.0 if F0[fi].get('rot') or F0[field].get('rot') else math.exp(-0.5 * ((kk - k) / 1.2) ** 2)   # axis: the whole circle
            if gk < 0.05: continue
            base = F0[fi][curve][kk]; rel = delta / max(r0, 1.0)
            tgt_idx.append(fi * per + off + kk); tgt_val.append(base + rel * base * gk * gf if fi != field else base + delta * gk); tgt_w.append(gk * gf)
    tgt_idx = np.array(tgt_idx); tgt_val = np.array(tgt_val); tgt_w = np.array(tgt_w)
    tol_curve = np.concatenate([np.full(NDIR, 3.0), np.full(NDIR, 10.0)])
    Wh = np.zeros(nf * per)
    for fi in range(nf):
        Wh[fi * per: fi * per + 2 * NDIR] = 1.0 / tol_curve * 0.5 * hold
        Wh[fi * per + 2 * NDIR: (fi + 1) * per] = np.sqrt(PRIO) / TOLH * hold
    lk = set(locks or ())
    for name in lk:
        for hname in LOCK_HANDLES.get(name, []):
            for fi in range(nf): Wh[fi * per + 2 * NDIR + HN.index(hname)] *= 10
        if name == 'spherical':
            Wh[0: 2 * NDIR] *= 10                               # the axis spot's two curves are the spherical look
    hold = np.ones(nf * per, bool); hold[tgt_idx] = False
    tw = 1.0 / 1.0                                              # target tolerance 1 um
    def res(v):
        return np.concatenate([(v[tgt_idx] - tgt_val) * tgt_w * tw * 3, (v[hold] - v0[hold]) * Wh[hold]])
    m0 = np.minimum(constraints(L), 0.0)                       # already-broken floors may not get worse; others must hold
    def full(Lx, v, m=None):                                    # targets + holds + construction barriers (real-lens floors)
        m = constraints(Lx) if m is None else m; m = m - m0 if len(m) == len(m0) else m; return np.concatenate([res(v), np.clip(-m, 0, None) * 100 + np.clip(0.05 - m, 0, None) * 5])
    p = np.zeros(P.n); kinds = np.array(P.kinds()); lim = np.where(kinds == 'focus', focus_budget, budget)
    hist = []; why = 'reached'; Lc = L; vcur = v0
    for it in range(max_steps):
        if stop is not None and stop(): why = 'stopped'; break
        r = full(Lc, vcur); J = np.zeros((len(r), P.n)); h = 2e-4
        cols = [(P, p + np.eye(P.n)[i] * h, nray) for i in range(P.n)]
        outs = list(mapper(_feat_cons, cols)) if mapper is not None else [_feat_cons(c) for c in cols]
        for i, o in enumerate(outs):
            if o is None: continue
            ri = full(None, o[0], o[1])
            if len(ri) == len(r): J[:, i] = (ri - r) / h
        # Levenberg step with the largest parameter change <= step (bisect lambda), inside the budget box; halve the step
        # (up to 3 times) when the real rays disagree with the linear model
        A = J.T @ J; g = J.T @ r; ok_step = False; st = step
        for _half in range(6):
            lo, hi = -8.0, 6.0; dp = np.zeros(P.n)
            for _ in range(28):
                lam = 10 ** ((lo + hi) / 2); dp = -np.linalg.solve(A + lam * np.eye(P.n), g)
                if np.abs(dp).max() > st: lo = (lo + hi) / 2
                else: hi = (lo + hi) / 2
            pn = np.clip(p + dp, -lim, lim)
            try:
                Ln = P.apply(pn); vn = _vec(features(Ln, nray))
            except Exception:
                st /= 2; continue
            rn = full(Ln, vn)
            if float(rn @ rn) < float(r @ r) - 1e-9: ok_step = True; break
            st /= 2
        if not ok_step:
            why = 'change budget used (0.2 mm per surface)' if np.any(np.abs(p) >= lim - 1e-6) else 'no further gain (other curves and locks hold it)'; break
        p, Lc, vcur = pn, Ln, vn
        got = (vcur[field * per + off + k] - r0) / delta if abs(delta) > 1e-9 else 1.0
        hist.append(dict(step=it + 1, reached=float(got), max_change_mm=float(np.abs(p).max())))
        if progress: progress(it + 1, max_steps, f'{got * 100:.0f}% of the drag')
        if got >= 0.95: why = 'reached'; break
        if np.any(np.abs(p) >= lim - 1e-9) and it > 2 and hist[-1]['reached'] - hist[-2]['reached'] < 0.02: why = 'change budget used (0.2 mm per surface)'; break
    else:
        why = 'step limit'
    got = (vcur[field * per + off + k] - r0) / delta if abs(delta) > 1e-9 else 1.0
    Fn = features(Lc, nray); side = []
    for fi in range(nf):
        d = Fn[fi]['handles'] - F0[fi]['handles']; side.append({h: round(float(v), 3) for h, v in zip(HN, d)})
    sk = [P.kinds()[i] for i in range(P.n)]
    return Lc, dict(reached=float(got), why=why, steps=len(hist), seconds=round(time.time() - t0, 1), r0=float(r0), r_target=float(r_target),
                    r_now=float(vcur[field * per + off + k]), max_sag_mm=float(np.abs(p[np.array(sk) == 'sag']).max(initial=0)),
                    max_air_mm=float(np.abs(p[np.array(sk) == 'air']).max(initial=0)), focus_mm=float(p[-1]), side_effects=side)


# ------------------------------------------------------------------------------------------------ structure moves
def _els(p):
    return [i for i, it in enumerate(p['sequence']) if not it.get('stop')]


def move_split(p, e):
    """Element e becomes two of the same glass with half the power each, 0.3 mm apart, and the two halves re-bent for
    the best traced MTF headroom (7 x 7 grid of bendings, then refined). A split into two halves that keep the old shared
    surface is the same lens optically, so a local polish has nothing to gain from it; bending the halves apart is what a
    split is for. (Third-order spherical as the target wrecked fast lenses' designed balance: don't go back.)"""
    p = copy.deepcopy(p); seq = p['sequence']; ix = _els(p)[e]; it = seq[ix]
    cf = O._c(it.get('radius_front')); cb = O._c(it.get('radius_back')); cm = (cf + cb) / 2; t = max(it['thickness'] * 0.6, 1.2)
    a = dict(radius_front=it.get('radius_front'), radius_back=O._r(cm), thickness=t, glass=it['glass'], air_after=0.3)
    b = dict(radius_front=O._r(cm), radius_back=it.get('radius_back'), thickness=t, glass=it['glass'])
    for k in ('cemented_to_next', 'air_after'):
        if k in it: b[k] = it[k]
    seq[ix:ix + 1] = [a, b]
    if ix > 0 and seq[ix - 1].get('cemented_to_next'): return p          # front half is cemented: its front stays
    if b.get('cemented_to_next'): return p                                # back half is cemented: its back stays
    base = dict(cfa=O._c(a['radius_front']), cba=cm, cfb=cm, cbb=O._c(b['radius_back']))
    f0 = O.Lens(p).f
    def score(da, db):
        a['radius_front'], a['radius_back'] = O._r(base['cfa'] + da), O._r(base['cba'] + da)
        b['radius_front'], b['radius_back'] = O._r(base['cfb'] + db), O._r(base['cbb'] + db)
        try:
            L = O.Lens(p); L.refocus(96); return -float(O.metrics(L, 96)['mtf_headroom'])
        except Exception:
            return float('inf')
    span = max(abs(cf - cb), 0.2 / f0) * 0.6
    grid = np.linspace(-span, span, 7); best = (score(0, 0), 0.0, 0.0)
    for da in grid:
        for db in grid:
            v = score(da, db)
            if v < best[0]: best = (v, da, db)
    g2 = np.linspace(-1, 1, 7) * (grid[1] - grid[0])                   # refine around the best
    for da in best[1] + g2:
        for db in best[2] + g2:
            v = score(da, db)
            if v < best[0]: best = (v, da, db)
    score(best[1], best[2]); return p


def move_remove(p, e):
    """Element e goes; its thickness and spaces become air (a cemented partner keeps its own surfaces)."""
    p = copy.deepcopy(p); seq = p['sequence']; ix = _els(p)[e]; it = seq[ix]
    if len(_els(p)) <= 3: raise ValueError('at least 3 elements')
    prev = seq[ix - 1] if ix > 0 else None
    gap = it['thickness'] + (it.get('air_after') or 0.0)
    if prev is not None and prev.get('cemented_to_next'):
        prev.pop('cemented_to_next', None); prev['air_after'] = gap if not it.get('cemented_to_next') else it['thickness']
    elif prev is not None and not prev.get('stop'):
        prev['air_after'] = (prev.get('air_after') or 0.0) + gap
    elif prev is not None and prev.get('stop'):
        prev['air_after'] = (prev.get('air_after') or 0.0) + gap
    if it.get('cemented_to_next') and ix + 1 < len(seq):
        pass                                                      # next element keeps its own front radius, now facing air
    del seq[ix]
    if seq and not seq[-1].get('stop'): seq[-1].pop('air_after', None)
    return p


def move_cement(p, e):
    """Elements e and e + 1 (air between) are cemented: both inner surfaces take their mean curvature."""
    p = copy.deepcopy(p); seq = p['sequence']; ix = _els(p)[e]; it = seq[ix]
    if ix + 1 >= len(seq) or seq[ix + 1].get('stop') or it.get('cemented_to_next'): raise ValueError('no air-spaced neighbour')
    nx = seq[ix + 1]; cm = (O._c(it.get('radius_back')) + O._c(nx.get('radius_front'))) / 2
    it['radius_back'] = O._r(cm); nx['radius_front'] = O._r(cm); gap = it.pop('air_after', 0.0) or 0.0; it['cemented_to_next'] = True
    nx['thickness'] = nx['thickness'] + 0.0; return p


def move_uncement(p, e):
    p = copy.deepcopy(p); seq = p['sequence']; ix = _els(p)[e]; it = seq[ix]
    if not it.get('cemented_to_next'): raise ValueError('not cemented')
    it.pop('cemented_to_next'); it['air_after'] = 0.2; return p


def neighbour_glasses(name, k=4):
    """Nearby catalogue glasses (nd, vd), excluding the glass itself and the cut ones (nd >= 1.845, P- moulding)."""
    g = O.glass_of(name); out = []
    for h in O.CAT:
        if h['name'] == g['name'] or h['nd'] >= 1.845 or h['name'].startswith('P-'): continue
        out.append((((h['nd'] - g['nd']) / 0.03) ** 2 + ((h['vd'] - g['vd']) / 4.0) ** 2, h['name']))
    out.sort(); return [n for _, n in out[:k]]


def move_glass(p, e, glass):
    """New glass for element e, keeping the element's power: both its curvatures scale by (n_old - 1) / (n_new - 1).
    A cemented partner's shared surface follows, and the partner's other surface moves so that its power stays too.
    (A bare swap changed the element's power by up to ~2x: the whole lens rescaled around it and collapsed to MTF ~0.05,
    which no short polish recovers. Person, 2026-12-18.)"""
    p = copy.deepcopy(p); seq = p['sequence']; ix = _els(p); i = ix[e]; it = seq[i]
    n0 = O.glass_of(it['glass'])['nd']; n1 = O.glass_of(glass)['nd']; k = (n0 - 1) / (n1 - 1)
    cf, cb = O._c(it.get('radius_front')), O._c(it.get('radius_back')); cf2, cb2 = cf * k, cb * k
    it['glass'] = glass; it['radius_front'], it['radius_back'] = O._r(cf2), O._r(cb2)
    prv = seq[i - 1] if i > 0 and not seq[i - 1].get('stop') and seq[i - 1].get('cemented_to_next') else None
    if prv is not None:                       # partner in front: its back is our front; keep its power with its front
        pf, pb = O._c(prv.get('radius_front')), O._c(prv.get('radius_back'))
        prv['radius_back'] = O._r(cf2); prv['radius_front'] = O._r(cf2 + (pf - pb))
    if it.get('cemented_to_next') and i + 1 < len(seq):
        nxt = seq[i + 1]; nf, nb = O._c(nxt.get('radius_front')), O._c(nxt.get('radius_back'))
        nxt['radius_front'] = O._r(cb2); nxt['radius_back'] = O._r(cb2 - (nf - nb))
    return _rebend(p, e)


def _rebend(p, e):
    """Bend element e (with its cemented partners' joint surfaces following, their powers held) for the best traced MTF
    headroom: a 1-D scan, then a refine. A new glass changes the element's spherical and coma even at equal power, and
    on fast lenses that alone flattens the MTF; the bending is the designer's first knob after a glass change."""
    seq = p['sequence']; i = _els(p)[e]
    grp = [i]
    while grp[0] > 0 and not seq[grp[0] - 1].get('stop') and seq[grp[0] - 1].get('cemented_to_next'): grp.insert(0, grp[0] - 1)
    while seq[grp[-1]].get('cemented_to_next') and grp[-1] + 1 < len(seq): grp.append(grp[-1] + 1)
    base = [(O._c(seq[j].get('radius_front')), O._c(seq[j].get('radius_back'))) for j in grp]
    def setd(d):
        for j, (cf, cb) in zip(grp, base): seq[j]['radius_front'], seq[j]['radius_back'] = O._r(cf + d), O._r(cb + d)
    def score(d):
        setd(d)
        try:
            L = O.Lens(p); L.refocus(96); return -float(O.metrics(L, 96)['mtf_headroom'])
        except Exception:
            return float('inf')
    f = float(p['focal_length']); span = 1.0 / f; grid = np.linspace(-span, span, 15)
    vals = [score(d) for d in grid]; b = int(np.argmin(vals)); best = (vals[b], grid[b])
    for d in best[1] + np.linspace(-1, 1, 9) * (grid[1] - grid[0]):
        v = score(d)
        if v < best[0]: best = (v, d)
    setd(best[1]); return p


def move_add(p, at, glass='N-BK7', rng=None):
    """A weak meniscus of 3 mm in the largest air space after element `at` (or before the first element, at = -1)."""
    p = copy.deepcopy(p); seq = p['sequence']; ix = _els(p)
    pos = 0 if at < 0 else ix[at] + 1
    L = O.Lens(p); R = 2.5 * L.f
    new = dict(radius_front=R, radius_back=R * 1.05, thickness=3.0, glass=glass, air_after=0.5)
    if at >= 0:
        prev = seq[ix[at]]
        if prev.get('cemented_to_next'): raise ValueError('inside a cemented group')
        gap = prev.get('air_after') or 0.0
        if gap < 4.0: raise ValueError('no room')
        prev['air_after'] = max(gap - 3.5, 0.2) / 2; new['air_after'] = max(gap - 3.5, 0.2) / 2
    seq.insert(pos, new)
    if seq and not seq[-1].get('stop'): seq[-1].pop('air_after', None)
    return p


def nudge(p, amp, rng):
    """Random bends: every curvature changed by up to amp x 1/f (scale-free), spaces by up to amp x 5%."""
    p = copy.deepcopy(p); f = float(p['focal_length'])
    for it in p['sequence']:
        if it.get('stop'): continue
        for k in ('radius_front', 'radius_back'):
            c = O._c(it.get(k)) + rng.normal(0, amp) / f; it[k] = O._r(c)
        if it.get('air_after'): it['air_after'] = max(0.1, it['air_after'] * (1 + rng.normal(0, amp * 0.25)))
    # cemented pairs must share their joint: copy back radius to the next front
    seq = p['sequence']
    for i, it in enumerate(seq):
        if it.get('cemented_to_next') and i + 1 < len(seq): seq[i + 1]['radius_front'] = it['radius_back']
    return p


def score(L):
    """Lower is better: polish merit at 256 rays (rms spot), soundness flags, element count."""
    m = O.metrics(L, 192); fl = O.soundness(L)
    bad = [f['key'] for f in fl if not f['ok']]
    return float(-m['mtf_headroom'] + 0.25 * len(bad) + 0.02 * len(L.el)), m, bad


def run_candidate(args):
    """Worker: apply a move to prescription p, polish, score. Module-level for multiprocessing."""
    p, label, fn_name, fn_args, iters = args
    try:
        q = globals()[fn_name](p, *fn_args)
        L = O.Lens(q); L2, log = polish(L, iters=iters)
        s, m, bad = score(L2)
        return dict(ok=True, label=label, score=s, metrics=m, flags=bad, prescription=L2.prescription(), log=log)
    except Exception as e:
        return dict(ok=False, label=label, error=str(e)[:200])


def _nudge_seeded(p, amp, seed):
    return nudge(p, amp, np.random.default_rng(seed))


def _composite(p, steps):
    for name, args in steps: p = globals()[name](p, *args)
    return p


def plan_moves(p, tau, n=8, seed=0):
    """Serializable candidate list for the tau search: (label, function name, args)."""
    rng = np.random.default_rng(seed); E = len(_els(p)); seq = p['sequence']; L = O.Lens(p); geo = O.element_geometry(L)
    pw = np.array([abs(g['power_f']) for g in geo]); single = []
    if tau < 0.25:
        amp = max(tau, 0.03) * 0.4
        return [(f're-bend, nudge {amp:.2f}', '_nudge_seeded', (amp, int(seed * 100 + j))) for j in range(n)]
    for e in np.argsort(-pw)[:3]: single.append((f'split element {e + 1}', 'move_split', (int(e),)))
    if E > 3:
        for e in np.argsort(pw)[:2]: single.append((f'remove element {e + 1}', 'move_remove', (int(e),)))
    els = _els(p)
    for e in range(E - 1):
        it = seq[els[e]]
        if it.get('cemented_to_next'): single.append((f'un-cement {e + 1}-{e + 2}', 'move_uncement', (e,)))
        elif not seq[els[e] + 1].get('stop') and (it.get('air_after') or 0) < 2.5: single.append((f'cement {e + 1}+{e + 2}', 'move_cement', (e,)))
    for e in range(E):
        for gname in neighbour_glasses(geo[e]['glass'], 2):
            single.append((f'element {e + 1}: {geo[e]["glass"]} -> {gname}', 'move_glass', (e, gname)))
    gaps = [(seq[els[e]].get('air_after') or 0.0, e) for e in range(E) if not seq[els[e]].get('cemented_to_next')]
    for g, e in sorted(gaps, reverse=True)[:2]:
        if g >= 4.0: single.append((f'add element after {e + 1}', 'move_add', (e,)))
    rng.shuffle(single); kinds = {}
    for m in single: kinds.setdefault(m[1], []).append(m)
    rr = []; order = [k for k in ('move_split', 'move_remove', 'move_glass', 'move_cement', 'move_uncement', 'move_add') if k in kinds]
    while any(kinds[k] for k in order):
        for k in order:
            if kinds[k]: rr.append(kinds[k].pop(0))
    single = rr
    if tau < 0.6:
        return single[:n]
    out = []; amp = tau * 0.25
    for j in range(n):
        a = single[rng.integers(len(single))]; steps = [(a[1], a[2])]; label = a[0]
        if rng.random() < tau - 0.3:
            b = single[rng.integers(len(single))]
            if b[0] != a[0] and b[1] not in ('move_split', 'move_remove', 'move_add') or a[1] not in ('move_split', 'move_remove', 'move_add'):
                steps.append((b[1], b[2])); label += ' + ' + b[0]
        steps.append(('_nudge_seeded', (amp, int(seed * 100 + j)))); label += f' + nudge {amp:.2f}'
        out.append((label, '_composite', (steps,)))
    return out


def _identity(p):
    return p


def candidate_worker(args):
    """run_candidate plus the drawing data, for the GUI's process pool."""
    import library as LB
    r = run_candidate(args)
    if r.get('ok'):
        try:
            L = O.Lens(r['prescription']); L.refocus(); r['section'] = O.section(L); r['prescription']['focus_shift_mm'] = L.dz
            r['prescription']['layout'] = LB.layout_name(r['prescription'])
        except Exception as e:
            r['ok'] = False; r['error'] = str(e)
    return r


def respec(L, fno_new, iters=12, progress=None, stop=None, max_ratio=2 ** 0.125):
    """Open up (or stop down) to a new f-number by continuation: eighth-stop steps, each followed by a short polish.
    A lens opened in one jump usually falls apart; stepping lets the polish follow. Returns the lens and a log."""
    L = L.clone(); f0 = L.fno; n = max(1, int(math.ceil(abs(math.log(fno_new / f0)) / math.log(max_ratio))))
    seq = [f0 * (fno_new / f0) ** ((i + 1) / n) for i in range(n)]; hist = []
    for i, fn in enumerate(seq):
        if stop is not None and stop(): break
        L.fno = fn; L.p = dict(L.p, f_number=fn); L.refocus()
        L, lg = polish(L, iters=iters, stop=stop)
        m = O.metrics(L, 192); hist.append(dict(f_number=round(fn, 3), headroom=round(m['mtf_headroom'], 3)))
        if progress: progress(i + 1, n, f'f/{fn:.2f}: headroom {m["mtf_headroom"]:.2f}')
    return L, dict(steps=hist)


def raw_worker(args):
    """Generate page: judge one raw network sample as it came out (focus refound only), and optionally after a short
    exact polish. Returns drawing data, metrics, the lj17 verdict and the soundness flags of both."""
    import library as LB, bar17 as B17
    p, label, iters = args
    def judge(L):
        H, _ = L.clear_apertures(); geo = O.element_geometry(L, H); m = O.metrics(L, 192, H)
        v = B17.verdict(L, 192, H, geo, m); fl = [f['key'] for f in O.soundness(L, geo, H) if not f['ok']]
        q = L.prescription(); q['focus_shift_mm'] = L.dz; q['layout'] = LB.layout_name(q)
        return dict(metrics=m, level=v['level'], misses=v['failed'][:6], flags=fl, section=O.section(L, H), prescription=q)
    try:
        L = O.Lens(p); L.refocus(); out = dict(ok=True, label=label, raw=judge(L))
        out['raw']['prescription']['name'] = label
        if iters > 0:
            L2, _ = polish(L, iters=iters); out['polished'] = judge(L2); out['polished']['prescription']['name'] = label + ', polished'
        return out
    except Exception as e:
        return dict(ok=False, label=label, error=str(e)[:200])


# ------------------------------------------------------------------------------------------------ structure edits that survive
# 2026-12-18 (person: "add element after" on the 105 f/1.8 example collapsed the lens). Measured: on fast lenses every bare
# structure edit (add a weak meniscus, remove, cement with the mean joint curvature) drops MTF headroom from ~1.2 to ~0.1:
# the edit changes element powers / third-order balance, the whole lens rescales to its focal length around it, and near
# MTF 0 the local polish has no slope to climb (20 steps: 0.1 -> 0.1-0.3). So an edit is tried several ways, each finished
# the way the model's search finishes its lenses (third-order + ray pre-opt, 30-step polish), and the best one is kept.

def _hold_power(it, side, c_new):
    """Set one surface of element dict `it` to curvature c_new and move the other so its thin-lens power stays."""
    cf, cb = O._c(it.get('radius_front')), O._c(it.get('radius_back')); dc = cf - cb
    if side == 'back': it['radius_back'] = O._r(c_new); it['radius_front'] = O._r(c_new + dc)
    else: it['radius_front'] = O._r(c_new); it['radius_back'] = O._r(c_new - dc)


def structure_variants(p, mv, e):
    """[(label, prescription)] ways of doing one structure edit (first = the plain edit)."""
    out = []
    def tryit(label, fn):
        try: out.append((label, fn()))
        except Exception: pass
    if mv == 'add':
        for g in ('N-BK7', 'N-LAK34', 'N-SF6'):
            tryit(f'add {g}', lambda g=g: move_add(p, e, glass=g))
        def thin_gap():                              # also where there is little room: a 2 mm element, gap kept >= 0.3 mm
            q = copy.deepcopy(p); seq = q['sequence']; ix = _els(q)[e] if e >= 0 else -1
            prev = seq[ix]; gap = prev.get('air_after') or 0.0
            if prev.get('cemented_to_next') or gap < 2.6: raise ValueError('no room')
            R = 2.5 * float(q['focal_length']); a = (gap - 2.0) / 2
            prev['air_after'] = a; seq.insert(ix + 1, dict(radius_front=R, radius_back=R * 1.05, thickness=2.0, glass='N-BK7', air_after=a)); return q
        if not out: tryit('add thin N-BK7', thin_gap)
    elif mv == 'remove':
        tryit('remove', lambda: move_remove(p, e))
        def absorb(where):                            # a neighbour takes over the removed element's thin-lens power
            q = copy.deepcopy(p); seq = q['sequence']; ix = _els(q); it = seq[ix[e]]
            n = O.glass_of(it['glass'])['nd']; phi = (n - 1) * (O._c(it.get('radius_front')) - O._c(it.get('radius_back')))
            j = e - 1 if where == 'front' else e + 1
            if j < 0 or j >= len(ix): raise ValueError('no neighbour')
            nb = seq[ix[j]]; m = O.glass_of(nb['glass'])['nd']; cf, cb = O._c(nb.get('radius_front')), O._c(nb.get('radius_back'))
            k = phi / (m - 1) / 2; nb['radius_front'] = O._r(cf + k); nb['radius_back'] = O._r(cb - k)
            return move_remove(q, e)
        tryit('remove, front neighbour takes its power', lambda: absorb('front'))
        tryit('remove, back neighbour takes its power', lambda: absorb('back'))
    elif mv == 'cement':
        tryit('cement (mean joint)', lambda: move_cement(p, e))
        def joint(keep):                              # joint = one element's own surface; the other keeps its power
            q = copy.deepcopy(p); seq = q['sequence']; ix = _els(q)[e]; it = seq[ix]; nx = seq[ix + 1]
            if nx.get('stop') or it.get('cemented_to_next'): raise ValueError('no air-spaced neighbour')
            gap = it.get('air_after') or 0.0
            if keep == 'front': _hold_power(nx, 'front', O._c(it.get('radius_back')))
            else: _hold_power(it, 'back', O._c(nx.get('radius_front')))
            q2 = move_cement(q, e); s2 = q2['sequence']; i2 = _els(q2)[e] + 1   # the closed gap goes to the next air space
            while i2 < len(s2) and s2[i2].get('cemented_to_next'): i2 += 1
            if i2 < len(s2) and s2[i2].get('air_after') is not None: s2[i2]['air_after'] = s2[i2]['air_after'] + gap
            return q2
        tryit('cement, joint = back of the front element', lambda: joint('front'))
        tryit('cement, joint = front of the back element', lambda: joint('back'))
    elif mv == 'split':
        tryit('split, halves re-bent', lambda: move_split(p, e))
    elif mv == 'uncement':
        tryit('un-cement', lambda: move_uncement(p, e))
    return out
