"""Extra pages of the GUI (numpy only): aberrations to read, the near-defocus region, bokeh, and vignetting.

- vignetting: relative illumination over the field through the lens's own clear apertures (every surface clips), from
  the light each field gets through the real entrance pupil (rays sampled over a disc larger than the paraxial pupil,
  so pupil aberration and pupil growth in wide lenses count), the image-side cos factors and the real chief-ray image
  height (distortion changes the image area each bundle lands on). Also the pupil footprints (cat's eyes).
  Note: the clear apertures are the ones the bar sizes for its own assumed pupils (corner 0.45 x 0.8 of the pupil),
  so the corner vignetting shown is the vignetting the bar allowed this design.
- aberrations: longitudinal spherical per colour (d, F, C, g: spherochromatism), secondary spectrum (paraxial focus vs
  wavelength 430-680 nm, from a 4-line dispersion fit of each glass), transverse ray fans (tangential and sagittal) at
  the axis, 0.7 field and corner, field curves (tangential and sagittal focus vs field), distortion and lateral colour
  vs field, Seidel sums in the owner's priority order.
- near focus: through-focus MTF (axis, 0.7 field, corner; t and s), field MTF at any defocus (contrast vs image
  height, the project's standing rule), and point images over field x defocus.
- bokeh: out-of-focus point images (lens at infinity focus, sensor moved: + = behind focus = background, - = front =
  foreground) at fields from the centre to the corner, through the real apertures; radial profiles and numbers.
"""
import base64, math
import numpy as np
import optics as O

LINES_NM = (435.835, 486.133, 587.562, 656.273)   # g, F, d, C


# ------------------------------------------------------------------------------------------------ dispersion
def _disp_coef(g):
    lam = np.array(LINES_NM) / 1000.0; n = np.array([g['ng'], g['nF'], g['nd'], g['nC']])
    A = np.stack([np.ones(4), lam ** -2, lam ** -4, lam ** 2], 1); return np.linalg.solve(A, n)


def n_of(g, lam_nm):
    a = _disp_coef(g); lam = np.asarray(lam_nm, float) / 1000.0
    return a[0] + a[1] * lam ** -2 + a[2] * lam ** -4 + a[3] * lam ** 2


def with_waves(L, lams_nm):
    """Clone of L whose index columns are the given wavelengths (nm)."""
    L2 = L.clone(); N = np.ones((len(L.c), len(lams_nm)))
    for e in L.el:
        N[e['front']] = n_of(O.glass_of(e['glass']), lams_nm)
    L2.n = N; return L2


# ------------------------------------------------------------------------------------------------ rays through the real apertures
def disc(n, r=1.0, jitter=False, seed=1):
    """About n points uniformly over a disc of radius r (square grid; jitter: one random point per cell, so images
    show no lattice lines)."""
    k = int(math.ceil(math.sqrt(n * 4 / math.pi))); g = (np.arange(k) + 0.5) / k * 2 - 1
    X, Y = np.meshgrid(g, g)
    if jitter:
        rng = np.random.default_rng(seed); X = X + (rng.random(X.shape) - 0.5) * 2 / k; Y = Y + (rng.random(Y.shape) - 0.5) * 2 / k
    m = X ** 2 + Y ** 2 <= 1; return X[m] * r, Y[m] * r, (2.0 * r / k) ** 2


def bundle_jit(L, q, n):
    """Rays of field q through the bar's pupil (as L.bundle) on a jittered grid, every wavelength: P, D, w (passing only)."""
    sm, ss = O.pupil_scale(q); px, py, _ = disc(n, 1.0, jitter=True, seed=int(q * 1000) + 7); Ps, Ds, ws = [], [], []
    for w in range(3):
        P, D = L.launch(q, px * ss, py * sm); P, D, ok, _, _ = L.trace(P, D, np.full(len(px), w)); Ps.append(P[ok]); Ds.append(D[ok]); ws.append(np.full(ok.sum(), w))
    return np.concatenate(Ps), np.concatenate(Ds), np.concatenate(ws)


def trace_clipped(L, q, px, py, w, H, tol=1.002):
    """Trace rays of field q (pupil coords px, py in units of the paraxial pupil radius) at wavelength index w; a ray
    that passes any surface above its clear aperture is blocked. Returns P, D at the image plane and the pass mask."""
    P, D = L.launch(q, px, py); P, D, ok, Hs, _ = L.trace(P, D, np.full(len(px), w))
    ok &= np.all(Hs <= H[:, None] * tol + 1e-9, 0); return P, D, ok


def vignetting(L, H=None, nq=11, nray=3000, footprints=True):
    if H is None: H, _ = L.clear_apertures()
    L0 = L.clone(); L0.dz = 0.0; R = 1.7; px, py, da = disc(nray, R, jitter=True); qs = np.linspace(0, 1, nq)
    A, foot, hs = [], [], []
    for q in qs:
        P, D, ok = trace_clipped(L0, q, px, py, 0, H); A.append(ok.sum() * da)
        y, okc = L0.chief(q); hs.append(y)
        if footprints and any(abs(q - v) < 1e-6 for v in (0.0, 0.5, 0.7, 0.9, 1.0)):
            foot.append(dict(q=round(float(q), 2), x=np.round(px[ok], 3)[::3].tolist(), y=np.round(py[ok], 3)[::3].tolist()))
    A = np.array(A); th = np.radians(L.hf * qs); hs = np.array(hs)
    dh = np.gradient(hs, th); E = np.empty(nq); E[0] = 1.0
    E[1:] = (A[1:] / A[0]) * np.cos(th[1:]) * np.sin(th[1:]) * L.f ** 2 / (hs[1:] * dh[1:])
    E = np.clip(E, 1e-6, None); himg = L.f * math.tan(math.radians(L.hf))
    bar_pupil = [O.pupil_scale(q)[0] * O.pupil_scale(q)[1] for q in qs]
    return dict(h=(qs * himg).tolist(), q=qs.tolist(), ri=E.tolist(), ri_ev=np.log2(E).tolist(), pupil_area=(A / A[0]).tolist(),
                cos4=(np.cos(th) ** 4).tolist(), bar_pupil=bar_pupil, footprints=foot, pupil_r=R)


# ------------------------------------------------------------------------------------------------ aberrations
def aberrations(L, H=None):
    if H is None: H, _ = L.clear_apertures()
    LW = with_waves(L, [587.562, 486.133, 656.273, 435.835]); LW.dz = 0.0   # d F C g; paraxial d image plane
    WN = ['d', 'F', 'C', 'g']
    # longitudinal spherical per colour (axis, meridional rays), mm from the paraxial d focus
    rho = np.linspace(0.04, 1.0, 25); lsa = {}
    for w, nm in enumerate(WN):
        P, D = LW.launch(0.0, np.zeros_like(rho), rho); P, D, ok, _, _ = LW.trace(P, D, np.full(len(rho), w))
        z = -P[:, 1] * D[:, 2] / D[:, 1]; lsa[nm] = np.where(ok, z, np.nan).tolist()
    # secondary spectrum: paraxial focus vs wavelength (um from d)
    lams = np.linspace(430, 680, 26); LS = with_waves(L, list(lams)); b = np.array([LS.efl_bfl(i)[1] for i in range(len(lams))])
    _, bd = L.efl_bfl(0); sec = ((b - bd) * 1000).tolist()
    # transverse ray fans at the current focus, the bar's pupils (as the MTF), um from the d chief ray
    LF = with_waves(L, [587.562, 486.133, 656.273]); LF.dz = L.dz; fans = []
    for q in (0.0, 0.7, 1.0):
        sm, ss = O.pupil_scale(q); t = np.linspace(-1, 1, 41)
        P0, D0 = LF.launch(q, np.zeros(1), np.zeros(1)); P0, _, _, _, _ = LF.trace(P0, D0, np.zeros(1, int)); yc = P0[0, 1]
        fan = dict(q=q, pupil=t.tolist(), tan={}, sag={})
        for w, nm in enumerate(WN[:3]):
            P, D = LF.launch(q, np.zeros_like(t), t * sm); P, D, ok, _, _ = LF.trace(P, D, np.full(len(t), w))
            fan['tan'][nm] = np.where(ok, (P[:, 1] - yc) * 1000, np.nan).tolist()
            P, D = LF.launch(q, t * ss, np.zeros_like(t)); P, D, ok, _, _ = LF.trace(P, D, np.full(len(t), w))
            fan['sag'][nm] = np.where(ok, P[:, 0] * 1000, np.nan).tolist()
        fans.append(fan)
    # field curves (d): tangential and sagittal focus from close ray pairs around the chief ray, mm from the paraxial plane
    qs = np.linspace(0.0, 1.0, 21); qs[0] = 0.01; eps = 0.03; ft, fs, dist, latF, latC, latg = [], [], [], [], [], []
    himg = L.f * math.tan(math.radians(L.hf))
    for q in qs:
        P, D = LW.launch(q, np.array([0.0, 0.0, eps]), np.array([eps, -eps, 0.0])); P, D, ok, _, _ = LW.trace(P, D, np.zeros(3, int))
        my = D[:, 1] / D[:, 2]; mx = D[:, 0] / D[:, 2]
        ft.append(float((P[1, 1] - P[0, 1]) / (my[0] - my[1])) if ok[:2].all() else np.nan)
        P0, D0 = LW.launch(q, np.zeros(1), np.zeros(1)); P0, D0, _, _, _ = LW.trace(P0, D0, np.zeros(1, int))
        # sagittal pair is symmetric about the meridional plane: focus where its x reaches 0
        fs.append(float(-P[2, 0] / mx[2]) if ok[2] else np.nan)
        ych = []
        for w in range(4):
            Pc, Dc = LW.launch(q, np.zeros(1), np.zeros(1)); Pc, Dc, _, _, _ = LW.trace(Pc, Dc, np.full(1, w)); ych.append(Pc[0, 1])
        ideal = L.f * math.tan(math.radians(L.hf * q)); dist.append((ych[0] - ideal) / ideal * 100)
        ff = O.FF_HALF_DIAG / himg
        latF.append((ych[1] - ych[0]) * 1000 * ff); latC.append((ych[2] - ych[0]) * 1000 * ff); latg.append((ych[3] - ych[0]) * 1000 * ff)
    names, T = O.seidel(L); tot = T.sum(0)
    order = ['spherical', 'axial colour', 'coma', 'astigmatism', 'lateral colour', 'distortion', 'petzval']
    return dict(lsa=dict(rho=rho.tolist(), **lsa), secondary=dict(nm=lams.tolist(), um=sec), fans=fans, focus_um=L.dz * 1000,
                field=dict(h=(qs * himg).tolist(), tan=ft, sag=fs, distortion=dist, latF=latF, latC=latC, latg=latg),
                seidel=[dict(name=n, total=float(tot[names.index(n)])) for n in order], fno=L.fno)


# ------------------------------------------------------------------------------------------------ images
def _blur(img, s):
    if s <= 0.3: return img
    r = int(math.ceil(3 * s)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    img = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), 0, img); return np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), 1, img)


COL = np.array([[0.75, 1.6, 0.75], [0.3, 0.4, 2.2], [2.2, 0.4, 0.3]])   # d, F, C display colours: the d/F/C 2:1:1 mix is white


def render(x, y, w, wt, cx, cy, half, n=72, blur=0.8, norm=None, tone=2.5):
    """RGB image (n x n, uint8, base64) of ray points x, y (um) with wavelength index w and weights wt, box centred at
    (cx, cy) of half width `half` (um). norm: intensity mapped to full brightness (default: the image's 99.5th pct)."""
    img = np.zeros((n, n, 3)); e = np.linspace(-half, half, n + 1)
    for k in range(3):
        m = w == k
        if not m.any(): continue
        Hh, _, _ = np.histogram2d(y[m] - cy, x[m] - cx, bins=[e, e], weights=wt[m]); Hh = _blur(Hh[::-1], blur)
        img += Hh[..., None] * COL[k][None, None]
    lum = img.max(-1); ref = norm if norm is not None else (np.quantile(lum[lum > 0], 0.995) if (lum > 0).any() else 1.0)
    out = 1 - np.exp(-tone * img / max(ref, 1e-12)); out = (np.clip(out / (1 - math.exp(-tone)), 0, 1) * 255).astype(np.uint8)
    return base64.b64encode(out.tobytes()).decode(), float(lum.max())


def _mtf_pts(Q, wk, FR, fno):
    ws = wk.sum(); nu_c = 1.0 / (O.LAM_D_MM * fno); qq = np.clip(FR / nu_c, None, 1.0); phi = np.arccos(qq); dl = 2 / np.pi * (phi - np.cos(phi) * np.sin(phi))
    Q = Q - (wk[:, None] * Q).sum(0) / ws; out = []
    for ax in (1, 0):
        ph = 2 * np.pi * FR[None, :] * Q[:, ax:ax + 1]
        cs = (wk[:, None] * np.cos(ph)).sum(0) / ws; sn = (wk[:, None] * np.sin(ph)).sum(0) / ws; out.append(np.sqrt(cs ** 2 + sn ** 2) * dl)
    return np.array(out)


def near_focus(L, span_mm=None, nd=41, nray=1500):
    """Through-focus MTF, field MTF at 9 defocus planes, point images over 5 fields x 7 defocus planes."""
    if span_mm is None: span_mm = max(0.02, 0.06 * L.fno)             # +-2 x the depth of focus for a 0.03 mm circle
    dzs = np.linspace(-span_mm, span_mm, nd); FR = L.freqs(); himg = L.f * math.tan(math.radians(L.hf))
    qf = np.linspace(0, 1, 11); planes = np.linspace(-span_mm, span_mm, 9); bundles = {}
    for q in sorted(set(np.round(np.concatenate([qf, O.FIELDS]), 4))):
        P, D, ok, w, _ = L.bundle(q, nray); bundles[q] = (P[ok], D[ok], w[ok])
    def at(q, dz):
        P, D, w = bundles[round(q, 4)]; t = dz / D[:, 2]; return P[:, :2] + D[:, :2] * t[:, None], w
    tf = []
    for q in (0.0, 0.7, 1.0):
        M = np.array([_mtf_pts(*(lambda Q, w: (Q, O.WW[w]))(*at(q, dz)), FR, L.fno) for dz in dzs])   # (nd, 2, F)
        tf.append(dict(q=q, tan=M[:, 0, :].T.tolist(), sag=M[:, 1, :].T.tolist()))
    fm = []
    for dz in planes:
        M = np.array([_mtf_pts(*(lambda Q, w: (Q, O.WW[w]))(*at(q, dz)), FR, L.fno) for q in qf])
        fm.append(dict(dz=float(dz), tan=M[:, 0, :].T.tolist(), sag=M[:, 1, :].T.tolist()))
    # point images: one scale for the whole grid
    cols = np.linspace(-span_mm, span_mm, 7); half = 0.6 * span_mm / L.fno * 1000 + 6
    grid = []
    for q in O.FIELDS:
        row = []; y0 = L.f * math.tan(math.radians(L.hf * q)); Pj, Dj, wj = bundle_jit(L, q, 5000)
        for dz in cols:
            t = dz / Dj[:, 2]; x = (Pj[:, 0] + Dj[:, 0] * t) * 1000; y = (Pj[:, 1] + Dj[:, 1] * t - y0) * 1000; w = wj; wt = O.WW[w]
            cy = float((wt * y).sum() / wt.sum()); b64, pk = render(x, y, w, wt, 0.0, cy, half, n=72, blur=1.0)
            row.append(dict(img=b64, dz=float(dz), peak=pk))
        grid.append(dict(q=q, cells=row))
    return dict(dz=(dzs * 1000).tolist(), freqs=O.MTF_FREQS, through=tf, planes=(planes * 1000).tolist(), field_h=(qf * himg).tolist(),
                field_mtf=fm, grid=grid, grid_dz=(cols * 1000).tolist(), grid_half_um=half, img_n=72, span_um=span_mm * 1000)


def bokeh(L, blur_pct=4.0, nray=24000, fields=(0.0, 0.35, 0.7, 1.0), n=96):
    """Out-of-focus point images through the real apertures. blur_pct = disc diameter on axis as % of the image
    diagonal. Returns back (+, background) and front (-, foreground) discs per field and the axis radial profiles."""
    H, _ = L.clear_apertures(); himg = L.f * math.tan(math.radians(L.hf)); Dbl = blur_pct / 100 * 2 * himg   # mm
    delta = Dbl * L.fno                                               # sensor shift for that disc (paraxial)
    px, py, da = disc(nray, 1.7, jitter=True); out = dict(blur_pct=blur_pct, delta_mm=delta, disc_um=Dbl * 1000, fields=[], profile={})
    half = 0.8 * Dbl * 1000; ref = None; tr = {}
    for q in fields:
        Ps, Ds, ws = [], [], []
        for w in range(3):
            P, D, ok = trace_clipped(L, q, px, py, w, H); Ps.append(P[ok]); Ds.append(D[ok]); ws.append(np.full(ok.sum(), w))
        tr[q] = (np.concatenate(Ps), np.concatenate(Ds), np.concatenate(ws))
    for q in fields:
        P, D, w = tr[q]; wt = O.WW[w] * da; y0 = L.f * math.tan(math.radians(L.hf * q)); cell = dict(q=q, y0=y0)
        for side, sgn in (('back', 1), ('front', -1)):
            t = sgn * delta / D[:, 2]; x = (P[:, 0] + D[:, 0] * t) * 1000; y = (P[:, 1] + D[:, 1] * t - y0) * 1000
            cx, cy = float((wt * x).sum() / wt.sum()), float((wt * y).sum() / wt.sum())
            if ref is None:                                               # brightness reference: the axis back disc
                e = np.linspace(-half, half, n + 1); Hh, _, _ = np.histogram2d(y, x, bins=[e, e], weights=wt); Hh = _blur(Hh, 1.1); ref = float(np.quantile(Hh[Hh > 0], 0.9)) * 1.4
            b64, pk = render(x, y, w, wt, cx, cy, half, n=n, blur=1.1, norm=ref, tone=1.6)
            m = w == 0; xx, yy, ww = x[m] - cx, y[m] - cy, wt[m]
            sxx = (ww * xx ** 2).sum() / ww.sum(); syy = (ww * yy ** 2).sum() / ww.sum()
            cell[side] = dict(img=b64, shape=float(math.sqrt(min(sxx, syy) / max(sxx, syy, 1e-12))), light=float(ww.sum() / (O.WW[0] * da * len(px[(px ** 2 + py ** 2) <= 1]))))
        out['fields'].append(cell)
    # radial profiles of the axis discs (d light; normalised to the mean inside the disc)
    P, D, w = tr[0.0]; m = w == 0
    for side, sgn in (('back', 1), ('front', -1)):
        t = sgn * delta / D[m, 2]; r = np.hypot(P[m, 0] + D[m, 0] * t, P[m, 1] + D[m, 1] * t) * 1000; R = np.quantile(r, 0.995)
        e = np.linspace(0, R * 1.15, 41); h, _ = np.histogram(r, e); area = np.pi * (e[1:] ** 2 - e[:-1] ** 2); dens = h / area
        inside = dens[(e[1:] < R * 0.9)]; dens = dens / max(inside.mean(), 1e-12)
        rim = dens[(e[:-1] > 0.85 * R) & (e[1:] <= R)].mean() if R > 0 else 0; core = dens[e[1:] < 0.5 * R].mean()
        out['profile'][side] = dict(r=((e[:-1] + e[1:]) / 2 / R).tolist(), v=np.nan_to_num(dens).tolist(), rim_to_centre=float(rim / max(core, 1e-12)))
    out['half_um'] = half; out['n'] = n; out['footprint'] = vignetting(L, H, nq=6, nray=2500, footprints=False)['pupil_area']
    return out
