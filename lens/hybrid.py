"""Hybrid aspheres: a glass asphere replaced by a thin plastic (UV-cured resin) layer on a spherical glass surface.

A measured option of the manufacturability study (owner, 2026-12-22), not a rule of the bar. The layer is one more
refracting surface, not an element: nothing here reaches the element rules (thickness, power, cemented groups, signs).
Works on one lens at a time as a plain surface list ('face' = an aspheric surface with glass on exactly one side), so it
does not depend on the layout list or on the asphere code of model.py.

The layer. Its outer face carries sphere + A4 + A6, the glass under it is a sphere (`base`), and its centre thickness follows
from the rule that the thinnest point out to 1.02 x the clear aperture is T_MIN. What real designs and makers use:
  material   index 1.5335, Abbe number 52.8 (Canon US2025251576A1, 48.5 mm f/1.46). Camera designs in our patent tables use
             1.517-1.554 and 38-53; centre 0.10-0.20 mm in most.
  T_MIN      0.05 mm: all four designs of that patent come down to 0.047-0.063 mm over their clear aperture.
  EASY       thickest point 0.35 mm, spread (thickest - thinnest) 0.20 mm: JPH05323104A puts UV-cured layers at up to about
             0.33 and 0.20 mm.
  HARD       0.80 mm with 0.70 mm spread: made on a 40 mm glass in US7070862B2 (0.10 to 0.80 mm). Thicker is not hybrid work.
  DIAM_MM    45 mm: the largest effective diameter in JPH05323104A (with a thermosetting resin up to 0.75 mm).
  SLOPE_DEG  40 degrees, the round B limit for every aspheric surface, glass or plastic.
  DNDT       -2.0e-4 per K: data sheet of a UV resin of index 1.520 (OrmoComp). Glass is taken as constant next to it.

swap(L) refits the lens with its aspheres made as layers so that every ray lands where it did (least squares over field,
pupil and colour), and report() gives thickness, class, MTF headroom before, after and warm or cold, and the colour."""
import numpy as np, torch
from lens import glass as TG, tokens as TK, tol3d as T3

RESIN = dict(nd=1.53352, vd=52.8)
T_MIN, CARRY, DIAM_MM, SLOPE_DEG, DNDT = 0.05, 1.02, 45.0, 40.0, -2.0e-4
EASY, HARD = (0.35, 0.20), (0.80, 0.70)                       # (thickest point, spread) in mm
PUPIL = {0.0: (1.0, 1.0), 0.7: (0.75, 1.0), 1.0: (0.45, 0.8)}  # (tall, wide), as the bar without a relative-illumination rule
FLOOR = np.array([0.5, 0.5, 0.3, 0.3, 0.15, 0.15])
FIELD_W = {0.0: 1.0, 0.7: 0.7, 1.0: 0.4}                       # weight of a field's ray errors in the fit
DT = torch.float64


def _split():
    """(nF - nd) / (nF - nC) over the catalogue as a line in the Abbe number and the token field dpgf (rms error 0.0006)."""
    n = TG.NDF.cpu().numpy(); vd = TG.NDVD[:, 1]; return np.linalg.lstsq(np.stack([vd, np.ones(len(vd)), TG.DPGF], 1), (n[:, 1] - n[:, 0]) / (n[:, 1] - n[:, 2]), rcond=None)[0]


_P = _split()


def index3(nd, vd, dpgf=0.0):
    """Indices at d, F, C from nd, vd and the distance from the normal dispersion line."""
    w = (nd - 1) / vd; p = _P @ np.array([vd, 1.0, dpgf]); return np.array([nd, nd + p * w, nd - (1 - p) * w])


# ------------------------------------------------------------------------------------------------ surface lists
def from_tokens(tok, S):
    """One token row set (L, 10 or 14) and its spec -> dict(c, d, n (S, 3), a (S, 2), stop, el [(front, back)], f, fno, hf).
    Lengths in f units, scaled to a focal length of exactly 1 as the model does; d[-1] is the paraxial image distance; glass
    from the tokens' nd, vd and dpgf."""
    t = np.asarray(tok, float); t = np.concatenate([t, np.zeros((len(t), max(0, 14 - t.shape[1])))], 1); K = TK.K; c, d, n, a, el, stop = [], [], [], [], [], 0; glued = False
    for r in t[t[:, 0] != TK.PAD]:
        if r[0] == TK.STOP: stop = len(c); c.append(0.0); d.append(r[K['space']]); n.append(np.ones(3)); a.append((0.0, 0.0)); continue
        if not glued: c.append(r[K['c_front']]); d.append(0.0); n.append(None); a.append(tuple(r[10:12]))
        d[-1] = r[K['thick']]; n[-1] = index3(r[K['nd']], r[K['vd']], r[K['dpgf']]); glued = r[K['cem']] > 0.5; el.append((len(c) - 1, len(c)))
        c.append(r[K['c_back']]); d.append(0.0 if glued else r[K['space']]); n.append(np.ones(3)); a.append(tuple(r[12:14]))
    L = dict(c=np.array(c), d=np.array(d), n=np.array(n), a=np.array(a), stop=stop, el=el, f=float(S[0]), fno=float(S[1]), hf=float(S[2]))
    k = paraxial(L)[0]; L.update(c=L['c'] * k, d=L['d'] / k, a=L['a'] * [k ** 3, k ** 5]); L['d'][-1] = paraxial(L)[1]; return L


def paraxial(L, w=0):
    """(focal length, back focus) in f units at wavelength w (0 = d, 1 = F, 2 = C)."""
    y, u, nb = 1.0, 0.0, 1.0
    for s in range(len(L['c'])):
        n = L['n'][s, w]; u = (nb * u - y * L['c'][s] * (n - nb)) / n; nb = n
        if s < len(L['c']) - 1: y = y + L['d'][s] * u
    return -1.0 / u, -y / u


def faces(L):
    """Aspheric surfaces that can carry a layer: glass on exactly one side. [(surface, +1 glass behind it / -1 in front)]."""
    g = L['n'][:, 0] > 1.0; return [(s, 1 if g[s] else -1) for s in np.flatnonzero((L['a'] != 0).any(1)) if g[s] != (s > 0 and g[s - 1])]


def sag(c, a, r):
    return c * r * r / (1 + np.sqrt(np.clip(1 - (c * r) ** 2, 1e-12, None))) + a[0] * r ** 4 + a[1] * r ** 6


def slope_deg(c, a, r):
    return np.degrees(np.arctan(np.abs(c * r / np.sqrt(np.clip(1 - (c * r) ** 2, 1e-12, None)) + 4 * a[0] * r ** 3 + 6 * a[1] * r ** 5)))


# ------------------------------------------------------------------------------------------------ rays
def _pupil(c, d, n, stop):
    """Entrance pupil position (B,) of a batch of surface lists."""
    def at_stop(y, u):
        nb = torch.ones(len(c), dtype=DT)
        for s in range(stop): m = n[:, s, 0]; u = (nb * u - y * c[:, s] * (m - nb)) / m; nb = m; y = y + d[:, s] * u
        return y
    if stop == 0: return torch.zeros(len(c), dtype=DT)
    o, z = torch.ones(len(c), dtype=DT), torch.zeros(len(c), dtype=DT); return at_stop(z, o) / at_stop(o, z)


def rays(L, V, px, py, fields=(0.0, 0.7, 1.0), upto=None):
    """Ray landing points of a batch V = (c, d, n, a): (B, fields, 3 wavelengths, Q, 2) in the plane d[-1] behind the last
    surface, their slopes, and the valid mask. upto = s: points on surface s instead (its radius squared in [..., 0])."""
    c, d, n, a = V; B, Sf = c.shape; zep = _pupil(c, d, n, L['stop']); z = torch.cat([torch.zeros(B, 1, dtype=DT), torch.cumsum(d, 1)], 1); out = []; S1 = Sf if upto is None else upto + 1
    pos = torch.stack([torch.zeros(B, S1, dtype=DT), torch.zeros(B, S1, dtype=DT), z[:, :S1]], -1)[:, None]; R = torch.eye(3, dtype=DT).expand(B, 1, S1, 3, 3); fno, one = torch.full((B,), L['fno'], dtype=DT), torch.ones(B, dtype=DT)
    for q in fields:
        sy, sx = (np.interp(q, list(PUPIL), [v[i] for v in PUPIL.values()]) for i in (0, 1)); O, D0 = TG.launch(zep, fno, one * L['hf'] * q, px * sx, py * sy); w3 = []
        for w in (0, 1, 2) if upto is None else (0,):
            P, D, ok = T3.trace(c[:, :S1], pos, R, n[:, None, :S1], O[:, None], D0[:, None], w, a[:, :S1]); P, D, ok = P[:, 0], D[:, 0], ok[:, 0]
            if upto is not None: w3.append((torch.stack([P[..., 0] ** 2 + P[..., 1] ** 2, P[..., 2]], -1), D[..., :2], ok)); continue
            sl = D[..., :2] / D[..., 2:3]; w3.append((P[..., :2] + (z[:, -1, None] - P[..., 2])[..., None] * sl, sl, ok))
        out.append([torch.stack(v, 1) for v in zip(*w3)])
    return [torch.stack(v, 1) for v in zip(*out)]


def batch(L): return tuple(torch.as_tensor(np.asarray(L[k], float), dtype=DT)[None] for k in 'cdna')


def clear(L, s, nrim=32):
    """Clear semi-aperture of surface s (f units): the rim of every beam up to the corner, skew rays included."""
    t = torch.arange(nrim, dtype=DT) * 2 * np.pi / nrim; P, _, ok = rays(L, batch(L), torch.cos(t), torch.sin(t), (0.0, 0.35, 0.7, 0.9, 1.0), upto=s); return float(torch.sqrt(torch.where(ok, P[..., 0], 0.0).max()))


def figures(L, nray=256, dn=None):
    """MTF figures (axis t, s, 0.7 field t, s, corner t, s) in the best axial focus, as the bar computes them. dn: change of
    the index behind every surface."""
    from lens import models
    c, d, n, a = batch(L); n = n if dn is None else n + torch.as_tensor(dn, dtype=DT)[None, :, None]; z = lambda *s: torch.zeros(1, 1, *s, dtype=DT); BR = models.get(4).BARS['lj17fa']
    f, _ = T3.figures(BR, c, d, n, _pupil(c, d, n, L['stop']), [], torch.tensor([[L['f'], L['fno'], L['hf']]], dtype=DT), torch.tensor([[*PUPIL[0.7], *PUPIL[1.0]]], dtype=DT), (z(1, 4), z(c.shape[1]), z(c.shape[1])), T3.TOL, nray, a)
    return np.nan_to_num(f[0, 0][[0, 1, 3]].reshape(6).cpu().numpy())


def colour(L):
    """(axial colour F - C, lateral colour F - C at 0.7 field and corner, distortion %) in um on the sensor, chief rays."""
    P, _, _ = rays(L, batch(L), torch.zeros(1, dtype=DT), torch.zeros(1, dtype=DT)); y = P[0, :, :, 0, 1].numpy() * L['f']; ideal = L['f'] * np.tan(np.radians(L['hf']))
    return 1e3 * L['f'] * (paraxial(L, 1)[1] - paraxial(L, 2)[1]), 1e3 * (y[1, 1] - y[1, 2]), 1e3 * (y[2, 1] - y[2, 2]), 100 * (abs(y[2, 0]) / ideal - 1)


# ------------------------------------------------------------------------------------------------ the layer
def thickness(L, s, side, h, npt=200):
    """Layer thickness (mm) on npt radii from the axis to h; s = first surface of the layer (the outer one if side is +1)."""
    r = np.linspace(0, h, npt); return (L['d'][s] + sag(L['c'][s + 1], L['a'][s + 1], r) - sag(L['c'][s], L['a'][s], r)) * L['f']


def add_layers(L, resin=RESIN, h=None):
    """The plain swap: every aspheric face becomes a layer. The glass keeps the vertex sphere and the outer face gets the
    departure x (n_glass - 1) / (n_resin - 1), which is the same lens to third order. L['layer'] = [(first surface, side, clear
    semi-aperture)], surfaces of the new list."""
    M = {k: np.array(L[k], float) for k in 'cdna'}; lay = []; stop = L['stop']; el = [list(e) for e in L['el']]; nr = index3(**resin); F = faces(L); hs = h or [clear(L, s) for s, _ in F]
    for (s0, side), hh in list(zip(F, hs))[::-1]:              # from the back, so earlier indices stay valid
        s = s0; ng = M['n'][s, 0] if side > 0 else M['n'][s - 1, 0]; a = M['a'][s] * (ng - 1) / (nr[0] - 1); c = M['c'][s]; ins = lambda v, i, x: np.insert(v, i, x, 0)
        if side > 0: M = dict(c=ins(M['c'], s, c), a=ins(M['a'], s, a), n=ins(M['n'], s, nr), d=ins(M['d'], s, 0.0)); M['a'][s + 1] = 0         # layer, glass
        else: M = dict(c=ins(M['c'], s + 1, c), a=ins(M['a'], s + 1, a), n=ins(M['n'], s, nr), d=ins(M['d'], s, 0.0)); M['a'][s] = 0             # glass, layer
        el = [[i + (i > s or (i == s and side > 0)) for i in e] for e in el]; stop += stop > s0; lay = [(s, side, hh)] + [(i + 1, q, x) for i, q, x in lay]
    N = dict(L, **M, stop=stop, el=[tuple(e) for e in el], layer=lay); set_thickness(N); N['d'][-1] = paraxial(N)[1]; return N


def set_thickness(L):
    """Centre thickness of every layer from T_MIN at its thinnest point; returns the spread (mm) per layer."""
    out = []
    for s, side, h in L['layer']: L['d'][s] = 0.0; t = thickness(L, s, side, CARRY * h); L['d'][s] = (T_MIN - t.min()) / L['f']; out.append(t.max() - t.min())
    return out


def variables(L, free):
    """Free parameters: [(array, index, column or None, step size)]. 'element': the coated element and the air on both sides of
    it; 'lens': every curvature and air gap. Always the layers' aspheres and the image distance."""
    S = len(L['c']); v = []; el = set(); g = L['n'][:, 0] > 1
    for s, side, h in L['layer']:
        outer = s if side > 0 else s + 1; v += [('a', outer, 0, 1 / h ** 4), ('a', outer, 1, 1 / h ** 6)]; el |= {s, s + 1, s + 2} if side > 0 else {s - 1, s, s + 1}
        if side > 0 and s and not g[s - 1]: el.add(('d', s - 1))
        if side < 0 and s + 1 < S - 1: el.add(('d', s + 1))
    curves = [s for s in range(S) if s != L['stop']] if free == 'lens' else sorted(i for i in el if not isinstance(i, tuple) and i != L['stop'])
    gaps = [s for s in range(S - 1) if not g[s]] if free == 'lens' else sorted({i[1] for i in el if isinstance(i, tuple)})
    return v + [('c', s, None, 1.0) for s in curves] + [('d', s, None, 1.0) for s in gaps] + [('d', S - 1, None, 1.0)]


def _edges(L):
    """Smallest air gap and glass thickness of every space between the axis and the clear aperture (mm), layers left out."""
    skip = {s for s, _, _ in L['layer']}; out = []
    for s in range(len(L['c']) - 1):
        if s in skip: continue
        r = np.linspace(0, min(L['H'][s], L['H'][s + 1]), 9); out.append((L['d'][s] + sag(L['c'][s + 1], L['a'][s + 1], r) - sag(L['c'][s], L['a'][s], r)).min() * L['f'])
    return np.array(out)


def swap(L, free='element', spread=EASY[1], resin=RESIN, iters=40, nray=40):
    """The lens with its aspheric faces made as layers, refitted by least squares (Levenberg-Marquardt, numeric derivatives)
    until its rays land where those of L do. A layer's spread above `spread` mm costs, so the glass sphere under it moves to
    the one that keeps the layer thin; air gaps and glass edges may not get smaller than L's (or 0.1 / 0.8 mm)."""
    M = add_layers(L, resin); fx, fy = TG.fib(nray); fx, fy = fx.to(DT), fy.to(DT); P0, _, ok0 = rays(L, batch(L), fx, fy); unit = 1e3 * L['f'] / (0.5 * L['fno'])          # ray error in units of about one Airy radius
    w = torch.tensor([FIELD_W[q] for q in FIELD_W], dtype=DT)[None, :, None, None, None] * unit / np.sqrt(ok0.numel()); var = variables(M, free); M['H'] = np.array([clear(M, s) for s in range(len(M['c']))])
    g = np.array([M['n'][s, 0] > 1 for s in range(len(M['c']) - 1) if s not in {i for i, _, _ in M['layer']}]); lo = np.minimum(_edges(M) + 1e-9, np.where(g, 0.8, 0.1))

    def lens(x):
        N = dict(M, c=M['c'].copy(), d=M['d'].copy(), a=M['a'].copy())
        for (k, i, j, u), v in zip(var, x):
            if j is None: N[k][i] += v * u
            else: N[k][i, j] += v * u
        return N, set_thickness(N)

    def resid(X):
        N, ex = zip(*[lens(x) for x in X]); P, _, ok = rays(M, tuple(torch.as_tensor(np.stack([q[k] for q in N]), dtype=DT) for k in 'cdna'), fx, fy); good = ok & ok0
        e = torch.where(good[..., None], P - P0, torch.where(ok0, 3.0 / unit, 0.0)[..., None]); hard = [np.concatenate([[max(0.0, s - spread) * 100 for s in sp], np.minimum(_edges(q) - lo, 0) * 10]) for q, sp in zip(N, ex)]
        return np.concatenate([(e * w).reshape(len(X), -1).numpy(), np.stack(hard)], 1)

    x = np.zeros(len(var)); r = resid(x[None])[0]; mu = 1e-3; h = 1e-7
    for _ in range(iters):
        J = ((resid(x + np.eye(len(x)) * h) - r) / h).T; A, b = J.T @ J, J.T @ r; D = np.diag(np.maximum(np.diag(A), 1e-12)); T = [mu * 10.0 ** k for k in (-2, -1, 0, 1, 2, 3)]
        X = np.stack([x - np.linalg.solve(A + m * D, b) for m in T]); R = np.nan_to_num(resid(X), nan=1e3); q = (R ** 2).sum(1); k = int(q.argmin()); old = (r ** 2).sum()
        if q[k] >= old: mu *= 100; 
        else: x, r, mu = X[k], R[k], max(T[k], 1e-12)
        if mu > 1e8 or (q[k] < old and old - q[k] < 1e-5 * old): break
    N, _ = lens(x); N['fit'] = float(np.sqrt((r ** 2).sum())); return N


def report(L, N, kelvin=30.0):
    """L glass, N hybrid. kind = thickness class of the worst layer (easy / hard / no); over = the other limits it breaks
    ('diameter', 'slope'); headroom = smallest MTF figure / floor (glass, hybrid, hybrid at +-kelvin after refocusing)."""
    out = []; over = set(); dn = np.zeros(len(N['c']))
    for s, side, h in N['layer']:
        t = thickness(N, s, side, CARRY * h); o = s if side > 0 else s + 1; r = np.linspace(0, CARRY * h, 200); sl = float(slope_deg(N['c'][o], N['a'][o], r).max()); dia = 2 * CARRY * h * L['f']; dn[s] = DNDT * kelvin
        kind = 'easy' if t.max() <= EASY[0] and np.ptp(t) <= EASY[1] + 5e-3 else 'hard' if t.max() <= HARD[0] and np.ptp(t) <= HARD[1] else 'no'; over |= {k for k, v in (('diameter', dia > DIAM_MM), ('slope', sl > SLOPE_DEG)) if v}
        out.append(dict(surface=int(o), centre=float(t[0]), thinnest=float(t.min()), thickest=float(t.max()), spread=float(np.ptp(t)), diameter=dia, slope=sl, kind=kind))
    a, b = figures(L), figures(N); ca, cb = colour(L), colour(N); kinds = [x['kind'] for x in out]; low = lambda f: float((f / FLOOR).min())
    return dict(layers=out, kind='no' if 'no' in kinds else 'hard' if 'hard' in kinds else 'easy', over=sorted(over), headroom=(low(a), low(b), min(low(figures(N, dn=q * dn)) for q in (1, -1))), figs=(a.tolist(), b.tolist()),
                axial_colour_um=(ca[0], cb[0]), lateral_colour_um=(ca[2], cb[2]), distortion=(ca[3], cb[3]), fit=N.get('fit'))
