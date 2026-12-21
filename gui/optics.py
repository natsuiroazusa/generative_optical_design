"""Exact optics of a lens prescription for the design GUI (numpy only, CPU, no torch).

A lens is the package's prescription dict (lens.api: focal_length, f_number, half_field_deg, sequence of elements and
the stop, radii and spaces in mm). Everything here follows lens/model.py's evaluate under the lj16 bar where that
matters, so the numbers agree with the search's own judge:

- rays start at the paraxial entrance pupil, EPD = f / f-number, object at infinity (lens.rt / lens.glass.launch);
- vignetted pupils of the 'cal' bar family (meridional x sagittal scale 1 x 1 on axis, 0.75 x 1 at 0.7 field,
  0.45 x 0.8 at the corner, interpolated linearly in between, as lookjob15-lenses/tools/fieldmtf.py);
- d, F, C weighted 0.5 / 0.25 / 0.25; one image plane for all fields at the best weighted focus of the axis bundle;
- MTF = geometric MTF (modulus of the mean phasor of the ray intercepts) x the diffraction-limited MTF at the
  f-number; frequencies in full-frame-equivalent lp/mm (20 lp/mm on a 21.63 mm image half-diagonal);
- clear apertures = largest real ray height per surface through the bar's pupils (axis, 0.7 field, corner);
  each surface turns flat beyond its own clear aperture (lj14 flats).

STANDING RULE of the project: MTF is shown as contrast vs field position (image height on x), never vs frequency.
"""
import json, math, os
import numpy as np
np.seterr(all="ignore")   # rays that miss a surface give NaN on purpose; they are masked

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'lens', 'data')
CAT = json.load(open(os.path.join(DATA, 'schott_curated.json'), encoding='utf-8'))
GLASS = {g['name'].upper(): g for g in CAT}
try:
    RHO = json.load(open(os.path.join(DATA, 'glass_density.json'), encoding='utf-8'))
except OSError:
    RHO = {}
RHO_DEFAULT = 3.2
WW = np.array([0.5, 0.25, 0.25])                 # d, F, C weights (bar wl_w)
LAM_D_MM = 0.5875618e-3
FF_HALF_DIAG = 21.63
FIELDS = [0.0, 0.5, 0.7, 0.85, 1.0]            # spot-diagram fields (fraction of the half field)
MTF_FREQS = [10.0, 20.0, 40.0]                  # full-frame-equivalent lp/mm shown in the field-MTF plot
MTF_W = {10.0: 0.3, 20.0: 0.5, 40.0: 0.2}       # the bar's weights (30% 10 + 50% 20 + 20% 40 lp/mm)
# lj16 MTF floors of the weighted figure (good / look), from lens.criteria (axis, 0.7, corner; t and s alike)
MTF_FLOOR_GOOD = {0.0: 0.5, 0.7: 0.3, 1.0: 0.15}
MTF_FLOOR_LOOK = {0.0: 0.3, 0.7: 0.15, 1.0: 0.05}
# sound-form limits: 95th percentile of 238 real lenses per f-number bin (lookjob15-lenses/form-check/form_limits.json)
FORM_LIMITS = {0.0: dict(td=0.432, bendmax=7.10, phisum=11.89), 2.05: dict(td=0.528, bendmax=7.11, phisum=16.73),
               2.95: dict(td=0.530, bendmax=14.55, phisum=27.99), 4.6: dict(td=0.650, bendmax=13.91, phisum=28.84)}
REAL_TD_MEDIAN = {0.0: 0.19, 2.05: 0.24, 2.95: 0.21, 4.6: 0.19}
MASS_COEF = np.array([-4.624, 0.782, 1.369, 0.610, 0.242]); MASS_SD = 0.59; MASS_CAP = 1.479


def pupil_scale(q):
    """(meridional, sagittal) pupil scale at field fraction q (bar 'cal' family)."""
    return float(np.interp(q, [0, 0.7, 1], [1, 0.75, 0.45])), float(np.interp(q, [0, 0.7, 1], [1, 1.0, 0.8]))


def fib(n):
    k = np.arange(n) + 0.5; r = np.sqrt(k / n); a = k * 2.399963229728653
    return r * np.cos(a), r * np.sin(a)


def model_glass_name(nd, vd):
    return f'MODEL {nd:.5f}/{vd:.2f}'


def glass_of(name):
    g = GLASS.get(str(name).upper())
    if g is None and str(name).upper().startswith('MODEL '):
        g = _model_glass(str(name))
    if g is None: raise ValueError(f'unknown glass {name!r}')
    return g


def _model_glass(name):
    """A Zemax-style model glass 'MODEL nd/vd': nF - nC from vd; the split of the dispersion and the g line follow the
    catalogue glass nearest in (nd, vd). Cached in GLASS so later lookups are plain."""
    try:
        nd, vd = (float(x) for x in name.split(None, 1)[1].split('/'))
    except Exception:
        return None
    b = min(CAT, key=lambda g: ((g['nd'] - nd) / 0.02) ** 2 + ((g['vd'] - vd) / 2.0) ** 2)
    d = (nd - 1) / vd; db = b['nF'] - b['nC']; fF = (b['nF'] - b['nd']) / db
    nF = nd + fF * d; nC = nF - d; ng = nF + b['PgF'] * d
    g = dict(name=model_glass_name(nd, vd), nd=nd, vd=vd, nF=nF, nC=nC, ng=ng, PgF=b['PgF'], price=b.get('price', 3.0),
             model=True, like=b['name'])
    GLASS[g['name'].upper()] = g
    RHO.setdefault(g['name'], RHO.get(b['name'], RHO_DEFAULT)) if isinstance(RHO, dict) else None
    return g


def _c(r):
    if r is None: return 0.0
    if isinstance(r, str):
        if r.lower() in ('flat', 'inf', 'infinity'): return 0.0
        r = float(r)
    r = float(r); return 0.0 if (math.isinf(r) or abs(r) > 1e9) else 1.0 / r


def _r(c):
    return None if abs(c) < 1e-12 else round(1.0 / float(c), 4)


def sag(c, h):
    return c * h * h / (1 + np.sqrt(np.clip(1 - (c * h) ** 2, 1e-12, None)))


class Lens:
    """Surfaces of a prescription. c (S,) curvature 1/mm, d (S,) distance to the next surface (last = to the image
    plane, at paraxial d-line focus + focus offset), n (S, 3) index after each surface (d, F, C), stop index,
    elements: list of dict(front, back, glass)."""

    def __init__(self, p, rescale=True):
        self.p = p
        self.f = float(p['focal_length']); self.fno = float(p['f_number'])
        self.hf = float(p['half_field_deg']) if p.get('half_field_deg') is not None else math.degrees(math.atan(FF_HALF_DIAG / self.f))
        self.bf_min = float(p.get('back_focus_min') or 15.0)
        self.bf_max = float(p['back_focus_max']) if p.get('back_focus_max') not in (None, '') else None   # None = no upper limit
        c, d, n, el = [], [], [], []; stop = None; pend = None
        seq = p['sequence']
        for k, it in enumerate(seq):
            last = k == len(seq) - 1
            if it.get('stop'):
                stop = len(c); c.append(0.0); d.append(float(it.get('air_after') or 0.0) if not last else 0.0); n.append([1.0, 1.0, 1.0]); continue
            g = glass_of(it['glass']); ng = [g['nd'], g['nF'], g['nC']]
            if pend is not None:                                   # front surface shared with the previous element's back
                fs = pend; n[fs] = ng; d[fs] = float(it['thickness'])
            else:
                fs = len(c); c.append(_c(it.get('radius_front'))); d.append(float(it['thickness'])); n.append(ng)
            bs = len(c); c.append(_c(it.get('radius_back'))); n.append([1.0, 1.0, 1.0])
            if it.get('cemented_to_next') and not last:
                d.append(0.0); pend = bs
            else:
                d.append(float(it.get('air_after') or 0.0) if not last else 0.0); pend = None
            el.append(dict(front=fs, back=bs, glass=g['name']))
        if stop is None: raise ValueError('the lens needs an aperture stop')
        self.c = np.array(c, float); self.d = np.array(d, float); self.n = np.array(n, float); self.stop = stop; self.el = el
        if rescale:
            f0, _ = self.efl_bfl(); k = f0 / self.f; self.c *= k; self.d /= k
        _, bfl = self.efl_bfl(); self.d[-1] = bfl
        self.dz = 0.0                                              # focus offset from the paraxial image plane (mm)

    def clone(self):
        L = Lens.__new__(Lens); L.__dict__.update(self.__dict__)
        L.c = self.c.copy(); L.d = self.d.copy(); L.n = self.n.copy(); L.el = [dict(e) for e in self.el]; L.p = dict(self.p); return L

    def set_efl(self):
        """Rescale to the spec focal length and put the image plane at the paraxial d focus (focus offset kept)."""
        f0, _ = self.efl_bfl(); k = f0 / self.f; self.c = self.c * k; self.d = self.d / k; _, bfl = self.efl_bfl(); self.d[-1] = bfl; return self

    # ------------------------------------------------------------------ first order
    def paraxial(self, y, u, w=0, upto=None, d=None, c=None):
        c = self.c if c is None else c; d = self.d if d is None else d; nb = 1.0; Y, U = [], []
        for s in range(len(c) if upto is None else upto):
            na = self.n[s, w]; u = (nb * u - y * c[s] * (na - nb)) / na; nb = na; Y.append(y); U.append(u)
            if s < len(c) - 1: y = y + d[s] * u
        return np.array(Y), np.array(U)

    def efl_bfl(self, w=0):
        Y, U = self.paraxial(1.0, 0.0, w); return -1.0 / U[-1], -Y[-1] / U[-1]

    def zep(self):
        """Entrance pupil position (mm behind surface 1)."""
        s = self.stop
        if s == 0: return 0.0
        def h(y0, u0):
            Y, U = self.paraxial(y0, u0, 0, upto=s); return Y[-1] + self.d[s - 1] * U[-1]
        ha, hb = h(0.0, 1.0), h(1.0, 0.0); return ha / hb

    # ------------------------------------------------------------------ real rays
    def launch(self, q, px, py):
        th = math.radians(self.hf * q); R = len(px); r = self.f / self.fno / 2; zep = self.zep()
        D = np.zeros((R, 3)); D[:, 1] = math.sin(th); D[:, 2] = math.cos(th)
        P = np.stack([px * r, py * r, np.full(R, zep)], -1); t = (P[:, 2] + 1.0) / D[:, 2]
        return P - t[:, None] * D, D

    def trace(self, P, D, w, keep=False):
        """Rays P, D (R, 3) from before surface 1; w (R,) wavelength index. Returns image positions (R, 3), directions,
        ok mask, ray heights per surface (S, R) and, with keep, every intercept (S + 2, R, 3)."""
        R = len(P); ok = np.ones(R, bool); nb = np.ones(R); z = 0.0; Hs = np.zeros((len(self.c), R)); pts = [P.copy()] if keep else None
        for s in range(len(self.c)):
            c = self.c[s]; na = self.n[s][w]; Pz = P[:, 2] - z
            a_ = c * (D * D).sum(-1); b_ = D[:, 2] - c * (P[:, 0] * D[:, 0] + P[:, 1] * D[:, 1] + Pz * D[:, 2])
            cc = c * (P[:, 0] ** 2 + P[:, 1] ** 2 + Pz ** 2) - 2 * Pz; disc = b_ * b_ - a_ * cc; ok &= disc >= 0
            t = cc / (b_ + np.sqrt(np.clip(disc, 0, None))); P = P + t[:, None] * D
            Nr = np.stack([-c * P[:, 0], -c * P[:, 1], 1 - c * (P[:, 2] - z)], -1); Nr /= np.linalg.norm(Nr, axis=-1, keepdims=True)
            ci = (Nr * D).sum(-1); mu = nb / na; k = 1 - mu * mu * (1 - ci * ci); ok &= k >= 0
            D = mu[:, None] * D + (np.sqrt(np.clip(k, 0, None)) - mu * ci)[:, None] * Nr; nb = na
            Hs[s] = np.hypot(P[:, 0], P[:, 1])
            if keep: pts.append(P.copy())
            z = z + (self.d[s] if s < len(self.c) - 1 else self.d[s] + self.dz)
        t = (z - P[:, 2]) / D[:, 2]; P = P + t[:, None] * D
        if keep: pts.append(P.copy())
        return P, D, ok, Hs, (np.array(pts) if keep else None)

    def bundle(self, q, nray=256, waves=(0, 1, 2), scale=None):
        """Rays of the field fraction q through the bar's vignetted pupil, every wavelength: (P, D, ok, w, weight)."""
        sm, ss = scale or pupil_scale(q); fx, fy = fib(nray); Ps, Ds, ws = [], [], []
        for w in waves:
            P, D = self.launch(q, fx * ss, fy * sm); Ps.append(P); Ds.append(D); ws.append(np.full(nray, w))
        w = np.concatenate(ws); P, D, ok, Hs, _ = self.trace(np.concatenate(Ps), np.concatenate(Ds), w)
        return P, D, ok, w, WW[w]

    def best_focus(self, nray=256):
        """Focus shift (mm) of the weighted best focus of the axis bundle (as lens.model: least-squares over d, F, C)."""
        old = self.dz; self.dz = 0.0
        P, D, ok, w, wt = self.bundle(0.0, nray); self.dz = old
        wt = np.where(ok, WW[w], 0.0); sl = D[:, :2] / D[:, 2:3]; m = lambda v: (v * wt[:, None]).sum(0) / wt.sum()
        p = P[:, :2] - m(P[:, :2]); u = sl - m(sl)
        return float(-(wt[:, None] * p * u).sum() / (wt[:, None] * u * u).sum())

    def refocus(self, nray=256):
        self.dz = self.best_focus(nray); return self.dz

    # ------------------------------------------------------------------ image quality
    def freqs(self, rel=None):
        """Full-frame-equivalent lp/mm -> lp/mm on this lens's own image (bar convention)."""
        himg = self.f * math.tan(math.radians(self.hf)); return np.asarray(rel if rel is not None else MTF_FREQS) * FF_HALF_DIAG / himg

    def mtf_at(self, q, nray=256, freqs=None):
        """(2, F): tangential and sagittal MTF at field fraction q (weighted d/F/C, geometric x diffraction)."""
        FR = self.freqs(freqs); P, D, ok, w, _ = self.bundle(q, nray); wk = np.where(ok, WW[w], 0.0); ws = wk.sum()
        nu_c = 1.0 / (LAM_D_MM * self.fno); qq = np.clip(FR / nu_c, None, 1.0); phi = np.arccos(qq); dl = 2 / np.pi * (phi - np.cos(phi) * np.sin(phi))
        if ws <= 0: return np.full((2, len(FR)), np.nan)
        Q = np.where(ok[:, None], P[:, :2], 0.0); Q = Q - (wk[:, None] * Q).sum(0) / ws; out = []
        for ax in (1, 0):
            ph = 2 * np.pi * FR[None, :] * Q[:, ax:ax + 1]
            cs = (wk[:, None] * np.cos(ph)).sum(0) / ws; sn = (wk[:, None] * np.sin(ph)).sum(0) / ws; out.append(np.sqrt(cs ** 2 + sn ** 2) * dl)
        return np.array(out)

    def field_mtf(self, nq=21, nray=256, freqs=None):
        qs = np.linspace(0, 1, nq); M = np.array([self.mtf_at(q, nray, freqs) for q in qs])   # (nq, 2, F)
        return qs, M

    def spot(self, q, nray=400):
        """Spot of field q: x, y (um, relative to the ideal image height), wavelength index, ok, ideal height (mm)."""
        P, D, ok, w, _ = self.bundle(q, nray); y0 = self.f * math.tan(math.radians(self.hf * q))
        return (P[:, 0]) * 1000, (P[:, 1] - y0) * 1000, w, ok, y0

    def chief(self, q, w=0):
        """Chief-ray height (mm) on the current image plane (distortion and lateral colour are read at the paraxial
        plane, focus offset 0, as lens.model does)."""
        P, D = self.launch(q, np.zeros(1), np.zeros(1)); P, D, ok, _, _ = self.trace(P, D, np.full(1, w)); return P[0, 1], bool(ok[0])

    def clear_apertures(self):
        """Largest real ray height per surface (mm), from the same rays as lens.model's rules: the axis pupil rim, the
        0.7-field meridional rim and chief ray, the corner's meridional and sagittal rim and chief ray (d line)."""
        m7, _ = pupil_scale(0.7); mc, sc = pupil_scale(1.0); H = np.zeros(len(self.c)); okall = True
        sets = ((0.0, [0, 0, 1, -1, 0, 0], [1, 0.70710678, 0, 0, 1, -1]), (0.7, [0, 0, 0], [m7, -m7, 0]),
                (1.0, [0, 0, 0, sc, -sc], [mc, -mc, 0, 0, 0]))
        for q, px, py in sets:
            P, D = self.launch(q, np.array(px, float), np.array(py, float)); _, _, ok, Hs, _ = self.trace(P, D, np.zeros(len(px), int))
            okall &= bool(ok.all()); H = np.maximum(H, np.where(ok[None], Hs, 0).max(1))
        return H, okall

    # ------------------------------------------------------------------ to dict
    def prescription(self):
        """Prescription dict of the current surfaces (radii from c, spaces from d), same format as the input."""
        seq = []; i = 0; el_by_front = {e['front']: e for e in self.el}
        S = len(self.c)
        s = 0
        while s < S:
            if s == self.stop:
                it = {'stop': True}
                if s < S - 1: it['air_after'] = round(float(self.d[s]), 4)
                seq.append(it); s += 1; continue
            e = el_by_front.get(s)
            if e is None: s += 1; continue
            it = {'radius_front': _r(self.c[e['front']]), 'radius_back': _r(self.c[e['back']]), 'thickness': round(float(self.d[e['front']]), 4), 'glass': e['glass']}
            nxt = el_by_front.get(e['back'])
            if nxt is not None: it['cemented_to_next'] = True
            elif e['back'] < S - 1: it['air_after'] = round(float(self.d[e['back']]), 4)
            seq.append(it); s = e['back'] if nxt is not None else e['back'] + 1
        out = {k: v for k, v in self.p.items() if k not in ('sequence',)}
        out['sequence'] = seq; out['back_focus'] = round(float(self.d[-1] + self.dz), 4)
        # the last element's air_after is the back focus: drop it (the image sits at focus)
        if seq and not seq[-1].get('stop'): seq[-1].pop('air_after', None)
        return out


# ---------------------------------------------------------------------- analyses
def seidel(L):
    """Per-surface Seidel contributions as transverse aberrations at the image (um, full aperture / full field):
    spherical (TSA), coma (sagittal coma), astigmatism (tangential - sagittal at the field edge), Petzval, distortion
    (um at the corner), axial colour (F - C, transverse), lateral colour (F - C). Sign: as computed; totals = sum."""
    c, d, n = L.c, L.d, L.n[:, 0]; dn = L.n[:, 1] - L.n[:, 2]; S = len(c)
    ymarg = L.f / (2 * L.fno); zep = L.zep(); ub = math.tan(math.radians(L.hf))
    y, u, yb, ubar = ymarg, 0.0, -zep * ub, ub; nb, dnb = 1.0, 0.0
    rows = []
    Hl = nb * (ubar * y - u * yb)                                 # Lagrange invariant
    for s in range(S):
        na = n[s]; dna = dn[s]
        A = nb * (y * c[s] + u); Ab = nb * (yb * c[s] + ubar)
        u2 = (nb * u - y * c[s] * (na - nb)) / na; ub2 = (nb * ubar - yb * c[s] * (na - nb)) / na
        dun = u2 / na - u / nb; d1n = 1 / na - 1 / nb; dcn = dna / na - dnb / nb
        S1 = -A * A * y * dun; S2 = -A * Ab * y * dun; S3 = -Ab * Ab * y * dun; S4 = -Hl * Hl * c[s] * d1n
        S5 = (Ab / A * (S3 + S4)) if abs(A) > 1e-12 else 0.0
        C1 = A * y * dcn; C2 = Ab * y * dcn
        rows.append([S1, S2, S3, S4, S5, C1, C2])
        if s < S - 1: y = y + d[s] * u2; yb = yb + d[s] * ub2
        u, ubar, nb, dnb = u2, ub2, na, dna
    R = np.array(rows); nu = n[-1] * u                              # final n'u' (marginal)
    # transverse aberrations (mm) -> um
    conv = np.array([1 / (2 * nu), 1 / (2 * nu), 1 / nu, 1 / (2 * nu), 1 / (2 * nu), 1 / nu, 1 / nu]) * 1000
    T = R * conv[None]
    names = ['spherical', 'coma', 'astigmatism', 'petzval', 'distortion', 'axial colour', 'lateral colour']
    return names, T


def element_geometry(L, H=None):
    """Per element: centre thickness, edge thickness at its rim (flats), mounting diameter, bending, power x f, mass."""
    if H is None: H, _ = L.clear_apertures()
    out = []
    for e in L.el:
        s1, s2 = e['front'], e['back']; c1, c2 = L.c[s1], L.c[s2]; t = L.d[s1]; h1, h2 = H[s1], H[s2]; R = max(h1, h2)
        r = np.linspace(0, R, 65)
        th = t - sag(c1, np.minimum(r, h1)) + sag(c2, np.minimum(r, h2))
        vol = np.trapezoid(2 * np.pi * r * np.clip(th, 0, None), r) / 1000 if hasattr(np, 'trapezoid') else np.trapz(2 * np.pi * r * np.clip(th, 0, None), r) / 1000
        g = glass_of(e['glass']); nd = g['nd']
        phi = ((nd - 1) * (c1 - c2) + (nd - 1) ** 2 * t * c1 * c2 / nd) * L.f
        bend = (c1 + c2) / (c1 - c2) if abs(c1 - c2) > 1e-12 else 0.0
        steep = max(abs(c1) * h1, abs(c2) * h2)
        out.append(dict(glass=g['name'], nd=nd, vd=g['vd'], centre=float(t), edge=float(th[-1]), diam=float(2 * R), h1=float(h1), h2=float(h2),
                        bending=float(bend), power_f=float(phi), mass_g=float(vol * RHO.get(g['name'], RHO_DEFAULT)), steep=float(steep),
                        price=float(g['price'])))
    return out


def form_measures(L):
    """The sound-form check of lookjob15-lenses/form-check (paraxial, scale-free): td (max centre thickness /
    diameter), bendmax, phisum (sum |element power| x f), rim (steepest |c x marginal height| opened to f/2)."""
    ym = L.f / (2 * L.fno); Ym, _ = L.paraxial(ym, 0.0)
    u0 = math.tan(math.radians(L.hf)); s = L.stop
    A, _ = L.paraxial(0.0, u0); B, _ = L.paraxial(1.0, u0); y0 = -A[s] / (B[s] - A[s]); Yc, _ = L.paraxial(y0, u0)
    h = np.abs(Ym) + np.abs(Yc); tds, bends, phis, rims = [], [], [], []
    for e in L.el:
        s1, s2 = e['front'], e['back']; D = 2 * max(h[s1], h[s2]); t = L.d[s1]; c1, c2 = L.c[s1], L.c[s2]; nd = L.n[s1, 0]
        tds.append(t / D); phis.append(abs((nd - 1) * (c1 - c2) * L.f))
        bends.append(abs(np.clip((c1 + c2) / (c1 - c2 + 1e-12), -50, 50)) if abs(c1 - c2) > 1e-9 else 0.0)
        rims.append(max(abs(c1) * abs(Ym[s1]), abs(c2) * abs(Ym[s2])) * L.fno / 2)
    return dict(td=np.array(tds), bend=np.array(bends), phi=np.array(phis), rim=np.array(rims))


def fno_bin(fno):
    return max(k for k in FORM_LIMITS if fno >= k) if fno >= 2.05 else 0.0


def soundness(L, geo=None, H=None):
    """Flags against real lenses: list of dict(key, label, value, limit, ok, elements, note)."""
    if H is None: H, _ = L.clear_apertures()
    geo = geo or element_geometry(L, H); fm = form_measures(L); b = fno_bin(L.fno); lim = FORM_LIMITS[b]; flags = []
    def add(key, label, value, limit, ok, els, note, sense='max'):
        flags.append(dict(key=key, label=label, value=float(value), limit=float(limit), ok=bool(ok), elements=[int(i) for i in els], note=note, sense=sense))
    td = fm['td']; add('td', 'element thickness / diameter', td.max(), lim['td'], td.max() <= lim['td'], np.flatnonzero(td > lim['td']),
                       f'real lenses at this f-number: median {REAL_TD_MEDIAN[b]:.2f}, 95% below {lim["td"]:.2f}')
    bd = fm['bend']; add('bend', 'strongest bending |q|', bd.max(), lim['bendmax'], bd.max() <= lim['bendmax'], np.flatnonzero(bd > lim['bendmax']),
                         'shape factor (c1 + c2) / (c1 - c2); 95% of real lenses below the limit')
    add('power', 'total element power (sum |phi| x f)', fm['phi'].sum(), lim['phisum'], fm['phi'].sum() <= lim['phisum'], [],
        'high = strong elements fighting each other')
    if L.f <= 35.0:
        rim = fm['rim']; add('rim', 'rim slope opened to f/2 (wide)', rim.max(), 0.8, rim.max() <= 0.8, np.flatnonzero(rim > 0.8),
                             'real wide lenses: median 0.62, none at 1 (a hemisphere at the beam edge)')
    import bar17 as B17
    Dc = np.array([2 * max(H[e['front']], H[e['back']]) for e in L.el]); cfl, edl = B17.glass_floors(Dc)
    ed = np.array([g['edge'] for g in geo])
    add('edge', 'edge thickness over its floor (mm)', (ed - edl).min(), 0.0, (ed >= edl - 1e-6).all(), np.flatnonzero(ed < edl - 1e-6),
        'lj17 floor max(0.8 mm, 0.025 x clear diameter)', sense='margin')
    ct = np.array([g['centre'] for g in geo])
    add('centre', 'centre thickness over its floor (mm)', (ct - cfl).min(), 0.0, (ct >= cfl - 1e-6).all(), np.flatnonzero(ct < cfl - 1e-6),
        'lj17 floor 0.05 x clear diameter, within 0.8-1.2 mm', sense='margin')
    f17 = B17.form_numbers(L, H)
    add('depth', 'glass depth (sum of centres / largest diameter)', f17['depth'], f17['depth_lim'], f17['depth'] <= f17['depth_lim'], [],
        f'lj17: real lenses with {len(L.el)} elements, 95% below the limit')
    add('shape', 'strongest |shape factor| (lj17)', f17['bend'].max(), f17['bend_lim'], f17['bend'].max() <= f17['bend_lim'],
        np.flatnonzero(f17['bend'] > f17['bend_lim']), 'lj17: 7.1 at f/2.8 and faster, 14 slower')
    th_cap = 0.25 * max(L.f, 47.6); add('thick', 'thickest element (mm)', ct.max(), th_cap, ct.max() <= th_cap, np.flatnonzero(ct > th_cap),
                                        'bank cap 0.25 x max(f, 47.6 mm)')
    # air: gaps between elements and iris room
    air_min = np.inf; sS = len(L.c)
    for s in range(sS - 1):
        if L.n[s, 0] == 1.0 and s not in (L.stop - 1, L.stop):
            h = max(H[s], H[s + 1]); e = L.d[s] + sag(L.c[s + 1], min(h, H[s + 1])) - sag(L.c[s], min(h, H[s])); air_min = min(air_min, L.d[s], e)
    if np.isfinite(air_min): add('air', 'tightest air gap (mm)', air_min, 0.0, air_min >= 0, [], 'lj16: edge contact allowed (>= 0)', sense='min')
    room = (L.d[L.stop - 1] if L.stop >= 1 else 0.0) + (L.d[L.stop] if L.stop < sS - 1 else 0.0)
    need = min(5.8, 0.106 * L.f) * (0.5 if L.stop in (0, sS - 1) else 1.0)
    add('iris', 'air at the stop, both sides (mm)', room, need, room >= need, [], 'lj16 iris room min(5.8 mm, 0.106 f)', sense='min')
    m = sum(g['mass_g'] for g in geo); N = len(L.el)
    pred = MASS_COEF[0] + MASS_COEF[1] * math.log(L.f) + MASS_COEF[2] * math.log(L.f / L.fno) + MASS_COEF[3] * math.log(math.tan(math.radians(L.hf))) + MASS_COEF[4] * N
    res = math.log(max(m, 1e-6)) - pred
    add('mass', 'glass mass vs real lenses of this spec (x)', math.exp(res), math.exp(MASS_CAP), res <= MASS_CAP, [],
        f'{m:.0f} g; real-lens fit for this spec {math.exp(pred):.0f} g (x{math.exp(MASS_SD):.1f} = 1 sd)')
    return flags


def metrics(L, nray=256, H=None):
    """Headline numbers: EFL, back focus, length, distortion, lateral and axial colour, MTF figures at the bar's
    fields vs the lj16 floors, glass cost and mass."""
    if H is None: H, okH = L.clear_apertures()
    else: okH = True
    f_d, bfl = L.efl_bfl(); _, bF = L.efl_bfl(1); _, bC = L.efl_bfl(2)
    dz0 = L.dz; L.dz = 0.0; y1, ok1 = L.chief(1.0); L.dz = dz0; ideal = L.f * math.tan(math.radians(L.hf)); dist = (y1 - ideal) / ideal * 100
    ff = FF_HALF_DIAG / ideal; lat = []
    dz0 = L.dz; L.dz = 0.0
    for q in (0.7, 1.0):
        yF, _ = L.chief(q, 1); yC, _ = L.chief(q, 2); lat.append(abs(yF - yC) * 1000 * ff)
    L.dz = dz0
    ax_um = (max(bfl, bF, bC) - min(bfl, bF, bC)) / L.fno * 1000
    import bar17 as B17
    fig = {}; w = np.array([MTF_W[k] for k in MTF_FREQS]); m20 = []
    for q in (0.0, 0.7, B17.FIELD9, 1.0):
        M = L.mtf_at(q, nray); fig[q] = (M * w[None]).sum(1)
        if q >= B17.FIELD9: m20 += list(M[:, MTF_FREQS.index(20.0)])
    head16 = min(min(fig[q][i] / MTF_FLOOR_GOOD[q] for i in range(2)) for q in (0.0, 0.7, 1.0))
    head = float(np.nanmin(np.concatenate([fig[q] for q in (0.0, 0.7, B17.FIELD9, 1.0)]) / B17.floors(L)))   # lj17 floors, 0.9 field too
    geo = element_geometry(L, H); length = float(L.d[:-1].sum() + L.d[-1] + L.dz)
    cost = sum(math.pi * ((g['diam'] / 2 + 1.0) ** 2) * g['centre'] / 1000 * g['price'] for g in geo)
    return dict(efl=float(f_d), back_focus=float(L.d[-1] + L.dz), length=length, distortion_pct=float(dist), lat_colour_um=[float(v) for v in lat],
                axial_colour_um=float(ax_um), mtf_fig={str(q): [float(v) for v in fig[q]] for q in fig}, mtf_headroom=float(head), mtf_headroom_lj16=float(head16),
                mtf20=[float(v) for v in m20], mtf20_headroom=float(np.nanmin(np.array(m20) / B17.MTF20['good'])),
                mtf_floor_good={str(k): v for k, v in MTF_FLOOR_GOOD.items()}, mass_g=float(sum(g['mass_g'] for g in geo)), cost=float(cost),
                diam=float(max(g['diam'] for g in geo)), rays_ok=bool(okH and ok1), elements=len(L.el), focus_shift_um=float(L.dz * 1000))


def section(L, H=None, nper=7):
    """Drawing data: element outlines (polylines z, y in mm), stop, image plane, meridional ray paths at the axis, 0.7
    field and corner (through the bar's pupils)."""
    if H is None: H, _ = L.clear_apertures()
    zs = np.concatenate([[0.0], np.cumsum(L.d[:-1])]); zimg = zs[-1] + L.d[-1] + L.dz; els = []
    for i, e in enumerate(L.el):
        s1, s2 = e['front'], e['back']; R = max(H[s1], H[s2]) * 1.02; y = np.linspace(-R, R, 41)
        zf = zs[s1] + sag(L.c[s1], np.minimum(np.abs(y), H[s1] * 1.02)); zb = zs[s2] + sag(L.c[s2], np.minimum(np.abs(y), H[s2] * 1.02))
        poly = [[float(a), float(b)] for a, b in zip(zf, y)] + [[float(a), float(b)] for a, b in zip(zb[::-1], y[::-1])]
        els.append(dict(i=i, poly=poly, glass=e['glass'], cem_next=bool(i + 1 < len(L.el) and L.el[i + 1]['front'] == s2)))
    rays = []
    z0 = -0.12 * zimg
    for q in (0.0, 0.7, 1.0):
        sm, _ = pupil_scale(q); py = np.linspace(-sm, sm, nper); px = np.zeros(nper)
        P, D = L.launch(q, px, py); t = (z0 - P[:, 2]) / D[:, 2]; P = P + t[:, None] * D
        _, _, ok, _, pts = L.trace(P, D, np.zeros(nper, int), keep=True)
        for j in range(nper):
            if ok[j]: rays.append(dict(q=q, pts=[[float(p[2]), float(p[1])] for p in pts[:, j]]))
    hs = float(H[L.stop]); himg = L.f * math.tan(math.radians(L.hf))
    return dict(elements=els, rays=rays, stop=dict(z=float(zs[L.stop]), h=hs), image=dict(z=float(zimg), h=float(himg)), zmax=float(zimg),
                hmax=float(max(H.max() * 1.02, himg)))


def analyse(L, nray=256, nq=21):
    """Everything the GUI shows for one lens."""
    H, okH = L.clear_apertures(); geo = element_geometry(L, H)
    qs, M = L.field_mtf(nq, nray)
    names, T = seidel(L)
    sp = []
    for q in FIELDS:
        x, y, w, ok, y0 = L.spot(q, 400); sp.append(dict(q=q, y0=float(y0), x=np.round(x[ok], 2).tolist(), y=np.round(y[ok], 2).tolist(), w=w[ok].tolist()))
    himg = L.f * math.tan(math.radians(L.hf))
    import bar17 as B17
    met = metrics(L, nray, H); ver = B17.verdict(L, nray, H, geo, met)
    fq = np.linspace(0, 1, nq); fl = np.array([B17.floor_curve(L, q) for q in fq])
    return dict(prescription=L.prescription(), metrics=met, bar=ver, soundness=soundness(L, geo, H), elements=geo, section=section(L, H),
                field_mtf=dict(h=(qs * himg).tolist(), freqs=MTF_FREQS, tan=M[:, 0, :].T.tolist(), sag=M[:, 1, :].T.tolist(),
                               floors_good=[[float(q * himg), float(fl[i, 0])] for i, q in enumerate(fq)],
                               floors_good_s=[[float(q * himg), float(fl[i, 1])] for i, q in enumerate(fq)]),
                seidel=dict(names=names, per_surface=np.round(T, 2).tolist(), total=np.round(T.sum(0), 2).tolist(),
                            surface_element=[next((i for i, e in enumerate(L.el) if s in (e['front'], e['back'])), -1) for s in range(len(L.c))], stop=L.stop),
                spots=sp)
