"""The lj17 bar (lens/model.py BARS['lj17'], docs/BAR_LJ17.md) in numpy, for the GUI's headline verdict and polish.

lj17 = lj16 plus: fast-wide cells (corner sagittal floor eased, lateral colour and distortion limits grown with the
field angle), glass floors that scale with the element, the 0.9 field (weighted figure and 20 lp/mm alone at 0.9 field
and corner), and sound form (glass depth, shape factor). Every rule is listed with its value and both limits, so the
page can say exactly which one a lens misses. lj16 numbers are kept for comparison (headroom_lj16).
"""
import math
import numpy as np
import optics as O

BAR = 'lj17'
FLOOR = dict(good=np.array([0.5, 0.5, 0.3, 0.3, 0.15, 0.15]), look=np.array([0.3, 0.3, 0.15, 0.15, 0.05, 0.05]))
CELL_MTF = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.08 / 0.15])
MTF20 = dict(good=0.08, look=0.03)
LAT = dict(good=10.0, look=20.0); DIST = dict(good=1.5, look=2.5); AXC = dict(good=80.0, look=120.0)
DEPTH = (0.5371, 0.1081); BEND = [(2.95, 7.1), (99.0, 14.0)]
FIELD9 = 0.9
TRACK_MAX_F = 2.5   # lj17 overall length limit (x max(f, 1.1 x 43.27 mm))


def _ramp(x, a, b):
    return float(np.clip((x - a) / (b - a), 0.0, 1.0))


def cells(L):
    """(wide, fast wide, colour) spec weights in [0, 1] (model.cell_w)."""
    w = _ramp(L.hf, 26.0, 31.0); return w, w * _ramp(L.fno, 4.0, 2.8), _ramp(L.hf, 26.0, 42.0)


def floors(L, level='good'):
    """MTF floors of the weighted figure, (8,) = axis t, s, 0.7 t, s, 0.9 t, s, corner t, s (eased in fast wide cells)."""
    _, fw, _ = cells(L); f6 = FLOOR[level] * (1 + fw * (CELL_MTF - 1)); a = (FIELD9 - 0.7) / 0.3
    f9 = f6[2:4] + a * (f6[4:6] - f6[2:4]); return np.concatenate([f6[:4], f9, f6[4:]])


def floor_curve(L, q, level='good'):
    """(t, s) floor at field fraction q, linear between axis, 0.7, 0.9 and corner."""
    f = floors(L, level); xs = [0.0, 0.7, FIELD9, 1.0]
    return float(np.interp(q, xs, f[0::2])), float(np.interp(q, xs, f[1::2]))


def colour_limits(L, level='good'):
    _, _, wc = cells(L); return LAT[level] * (1 + wc * 2.5), DIST[level] * (1 + wc * 1.0)


def mtf_numbers(L, nray=256):
    """Weighted figures (8,) and 20 lp/mm alone (4,) = 0.9 t, s, corner t, s."""
    w = np.array([O.MTF_W[k] for k in O.MTF_FREQS]); figs, m20 = [], []
    for q in (0.0, 0.7, FIELD9, 1.0):
        M = L.mtf_at(q, nray); figs += list((M * w[None]).sum(1))
        if q >= FIELD9: m20 += list(M[:, O.MTF_FREQS.index(20.0)])
    return np.nan_to_num(np.array(figs), nan=0.0), np.nan_to_num(np.array(m20), nan=0.0)


def form_numbers(L, H):
    """Glass depth (sum centre / largest element clear diameter) and its limit, max |shape factor| and its limit."""
    t = np.array([L.d[e['front']] for e in L.el]); D = np.array([2 * max(H[e['front']], H[e['back']]) for e in L.el])
    q = []
    for e in L.el:
        c1, c2 = L.c[e['front']], L.c[e['back']]; dc = c1 - c2
        q.append(min(abs((c1 + c2) / dc), 50.0) if abs(dc) > 1e-9 else 50.0)
    q = np.array(q); dep = t.sum() / D.max(); lim = DEPTH[0] * math.exp(DEPTH[1] * len(L.el))
    blim = next(v for edge, v in BEND if L.fno <= edge)
    return dict(depth=float(dep), depth_lim=float(lim), bend=q, bend_lim=float(blim), D=D, t=t)


def glass_floors(D):
    """Per-element (centre, edge) floors in mm from the clear diameter (lj17)."""
    return np.clip(0.05 * D, 0.8, 1.2), np.maximum(0.8, 0.025 * D)


def verdict(L, nray=256, H=None, geo=None, met=None):
    """Every lj17 rule: dict(level, headroom, headroom_lj16, rules=[...], failed=[labels]); rule = dict(key, label, value,
    good, look, sense ('min' = value must be >= limit, 'max' = <=, 'abs' = |value| <=), ok_good, ok_look, elements, group)."""
    if H is None: H, okH = L.clear_apertures()
    else: okH = True
    geo = geo or O.element_geometry(L, H); rules = []

    def add(key, label, value, good, look, sense, group, els=()):
        v = float(value)
        chk = (lambda lim: v >= lim - 1e-9) if sense == 'min' else (lambda lim: abs(v) <= lim + 1e-9) if sense == 'abs' else (lambda lim: v <= lim + 1e-9)
        rules.append(dict(key=key, label=label, value=v, good=float(good), look=float(look), sense=sense, group=group,
                          ok_good=bool(chk(good)), ok_look=bool(chk(look)), elements=[int(i) for i in els]))

    figs, m20 = mtf_numbers(L, nray); fg = floors(L, 'good'); fl = floors(L, 'look')
    names = ['axis t', 'axis s', '0.7 field t', '0.7 field s', '0.9 field t', '0.9 field s', 'corner t', 'corner s']
    for i, nm in enumerate(names): add(f'mtf{i}', f'MTF figure, {nm}', figs[i], fg[i], fl[i], 'min', 'image')
    for i, nm in enumerate(['0.9 field t', '0.9 field s', 'corner t', 'corner s']):
        add(f'm20_{i}', f'20 lp/mm alone, {nm}', m20[i], MTF20['good'], MTF20['look'], 'min', 'image')
    met = met or O.metrics(L, nray, H)
    lg, dg = colour_limits(L, 'good'); ll, dl = colour_limits(L, 'look')
    for i, nm in enumerate(['0.7 field', 'corner']): add(f'lat{i}', f'lateral colour, {nm} (um)', met['lat_colour_um'][i], lg, ll, 'max', 'image')
    add('axc', 'axial colour blur (um)', met['axial_colour_um'], AXC['good'], AXC['look'], 'max', 'image')
    add('dist', 'distortion (%)', met['distortion_pct'], dg, dl, 'abs', 'image')
    # construction
    D = np.array([2 * max(H[e['front']], H[e['back']]) for e in L.el]); cf, ef = glass_floors(D)
    ct = np.array([g['centre'] for g in geo]); ed = np.array([g['edge'] for g in geo])
    mc = ct - cf; me = ed - ef
    add('centre', 'glass centre over its floor (mm)', mc.min(), 0, 0, 'min', 'build', np.flatnonzero(mc < 0))
    add('edge', 'glass edge over its floor (mm)', me.min(), 0, 0, 'min', 'build', np.flatnonzero(me < 0))
    dt = D / np.maximum(ct, 1e-6); add('dt', 'diameter / centre thickness', dt.max(), 35, 35, 'max', 'build', np.flatnonzero(dt > 35))
    steep = np.array([g['steep'] for g in geo]); st = steep[1:] if len(steep) > 1 else steep
    add('steep', 'steepest surface |c| x clear radius (not the front element)', st.max(), 0.85, 0.85, 'max', 'build',
        [i + 1 for i in np.flatnonzero(st > 0.85)] if len(steep) > 1 else [])
    S = len(L.c); air_min = np.inf
    for s in range(S - 1):
        if L.n[s, 0] == 1.0 and s not in (L.stop - 1, L.stop):
            h = max(H[s], H[s + 1]); e = L.d[s] + O.sag(L.c[s + 1], min(h, H[s + 1])) - O.sag(L.c[s], min(h, H[s])); air_min = min(air_min, L.d[s], e)
    if np.isfinite(air_min): add('air', 'tightest air gap (mm)', air_min, 0.0, 0.0, 'min', 'build')
    room = (L.d[L.stop - 1] if L.stop >= 1 else 0.0) + (L.d[L.stop] if L.stop < S - 1 else 0.0)
    need = min(5.8, 0.106 * L.f) * (0.5 if L.stop in (0, S - 1) else 1.0)
    add('iris', 'air at the stop, both sides (mm)', room, need, need, 'min', 'build')
    add('bf', 'back focus, paraxial (mm)', L.d[-1], L.bf_min, L.bf_min, 'min', 'build')
    if getattr(L, 'bf_max', None) is not None: add('bf_max', 'back focus, paraxial, at most (mm)', L.d[-1], L.bf_max, L.bf_max, 'max', 'build')
    scl = max(1.0, 1.1 * 43.27 / L.f); cap = 0.4 * L.f * scl                       # lj11 wide rule: limits against max(f, 1.1 x diagonal)
    add('thick', 'thickest element (mm)', ct.max(), cap, cap, 'max', 'build', np.flatnonzero(ct > cap))
    tr = float(L.d[:-1].sum()); add('track', 'length, first surface to last (mm)', tr, TRACK_MAX_F * L.f * scl, TRACK_MAX_F * L.f * scl, 'max', 'build')
    fm = form_numbers(L, H)
    add('depth', 'glass depth (sum of centres / largest diameter)', fm['depth'], fm['depth_lim'], fm['depth_lim'], 'max', 'form')
    add('shape', 'strongest |shape factor|', fm['bend'].max(), fm['bend_lim'], fm['bend_lim'], 'max', 'form', np.flatnonzero(fm['bend'] > fm['bend_lim']))
    rays = bool(okH and met['rays_ok'])
    good = rays and all(r['ok_good'] for r in rules); look = rays and all(r['ok_look'] for r in rules)
    head = float(min(figs / fg)); m20h = float(min(m20 / MTF20['good']))
    lj16 = np.array([0.5, 0.5, 0.3, 0.3, 0.15, 0.15]); f6 = figs[[0, 1, 2, 3, 6, 7]]
    return dict(bar=BAR, level='good' if good else 'look' if look else 'fails', headroom=head, headroom_20=m20h,
                headroom_lj16=float(min(f6 / lj16)), rays_ok=rays, rules=rules, cells=dict(zip(('wide', 'fast_wide', 'colour'), cells(L))),
                failed=[r['label'] for r in rules if not r['ok_good']])
