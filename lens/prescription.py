"""Token rows -> prescription dicts in mm (the format of the GUI's library / gate-picks picks.json), for export and for
the independent checker (round B). Scale: the paraxial focal length of the token lens (d line) is set to the spec's f;
the back focus is the paraxial one at that scale. Aspheres (14-field rows): asph_front / asph_back = [A4, A6] in mm
(z = c r^2 / (1 + sqrt(1 - c^2 r^2)) + A4 r^4 + A6 r^6, r and z in mm, conic 0)."""
import numpy as np
from lens import tokens as TK, glass as TG

K = TK.K


def _surfaces(r):
    """Surfaces of one row (padding removed): list of (curvature, index after, gap after) in token units, and the
    element / stop items they came from."""
    S = []; n_after = lambda e: float(e[K['nd']])
    for i, t in enumerate(r):
        if int(round(t[K['kind']])) == 2:
            if S: S[-1][2] += float(t[K['space']])
            else: S.append([0.0, 1.0, float(t[K['space']])])
            continue
        cem_prev = i > 0 and int(round(r[i - 1][K['kind']])) == 1 and r[i - 1][K['cem']] > 0.5
        if not cem_prev: S.append([float(t[K['c_front']]), n_after(t), float(t[K['thick']])])
        else: S[-1][1] = n_after(t); S[-1][2] = float(t[K['thick']])
        if t[K['cem']] > 0.5: S.append([float(t[K['c_back']]), None, 0.0])     # joint: index of the next element, filled there
        else: S.append([float(t[K['c_back']]), 1.0, float(t[K['space']])])
    return S


def efl_bfl(r):
    """Paraxial focal length and back focus (token units) of one row, d line."""
    y, u, n = 1.0, 0.0, 1.0; S = _surfaces(r)
    for j, (c, n2, d) in enumerate(S):
        n2 = 1.0 if n2 is None else n2
        u = (n * u - y * (n2 - n) * c) / n2; n = n2
        if j < len(S) - 1: y = y + d * u
    return -1.0 / u, -y / u


def to_prescription(tok, S, name='', extra=None):
    """One token row (L, 10 or 14) and its spec (f mm, f-number, half field deg, bf low, bf high) -> dict in mm."""
    r = np.asarray(tok, float); r = r[np.rint(r[:, K['kind']]) != 0]; asph = r.shape[1] >= TK.NF14
    f_t, b_t = efl_bfl(r); S = np.asarray(S, float); k = S[0] / f_t; seq = []
    R = lambda c: None if abs(c) < 1e-12 else float(k / c)
    for i, t in enumerate(r):
        last = i == len(r) - 1
        if int(round(t[K['kind']])) == 2:
            it = {'stop': True}
            if not last: it['air_after'] = float(t[K['space']] * k)
            seq.append(it); continue
        gi = int(round(t[K['glass']])); g = TG.CAT[gi]['name'] if 0 <= gi < TG.NG else None
        it = {'radius_front': R(t[K['c_front']]), 'radius_back': R(t[K['c_back']]), 'thickness': float(t[K['thick']] * k), 'glass': g,
              'nd': float(t[K['nd']]), 'vd': float(t[K['vd']])}
        if g is not None: it['nF'], it['nC'] = float(TG.CAT[gi]['nF']), float(TG.CAT[gi]['nC'])   # the indices the tracer uses (checker: nd / vd alone are too coarse at f/2)
        if asph:
            for side in ('f', 'b'):
                a4, a6 = float(t[K[f'a4{side}']]), float(t[K[f'a6{side}']])
                if a4 or a6: it['asph_front' if side == 'f' else 'asph_back'] = [a4 / k ** 3, a6 / k ** 5]
        if t[K['cem']] > 0.5 and not last: it['cemented_to_next'] = True
        elif not last: it['air_after'] = float(t[K['space']] * k)
        seq.append(it)
    p = dict(name=name, focal_length=float(S[0]), f_number=float(S[1]), half_field_deg=float(S[2]),
             back_focus_min=float(S[3]), back_focus_max=None if len(S) < 5 or S[4] >= 1e8 else float(S[4]),
             sequence=seq, back_focus=float(b_t * k))
    p.update(extra or {}); return p
