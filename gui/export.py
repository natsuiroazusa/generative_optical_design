"""Export a prescription for a lens designer's own tools: Zemax OpticStudio (.zmx, sequential, ASCII), CODE V (.seq)
and a plain text table. Object at infinity; entrance pupil diameter f / f-number; d, F, C at weights 2:1:1 (the GUI's
MTF weights) with d primary; 12 fields (the most that OpticStudio's student edition reads) at 0, 3, 6, 9,
11 and 13 to 19 nineteenths of the half field angle: places where OpticStudio's MTF-against-field table
calculates, packed towards the corner, where the vignetting factors change fastest; vignetting factors set to
the beams the rules judge (0.7 field 0.75 x 1, corner 0.45 x 0.8 of the stop, opening towards the corner from 100 mm
up as in bar lj19), with ray aiming Real beyond 20 degrees half field so that they apply at the real stop; image plane
at the GUI's focus (paraxial back focus + focus shift). Semi-diameters: when the prescription gives
clear_semi_diam_mm (per element, front and back) they are written as fixed apertures; otherwise the GUI's clear
apertures are written as automatic ones, which do not cut the beam (they are sized for paraxial pupils and can be too
small for the judged beams of wide lenses). Glass names are SCHOTT catalogue names.
"""
import math, time
import numpy as np
import optics as O

FIELDS = tuple(k / 19 for k in (0, 3, 6, 9, 11, 13, 14, 15, 16, 17, 18, 19))
# bar lj19's beams (lens.model.VIG_LONG): from 100 to 200 mm (linear in the log of the focal length) the corner beams open
# up to these (meridional, sagittal) shares at 0.7 field and at the corner, f/2.8 and faster / f/4 and slower
VIG_LONG = dict(f=(100.0, 200.0), fno=(2.8, 4.0), fast=(0.90, 1.0, 0.65, 0.93), slow=(0.95, 1.0, 0.79, 0.95))


def _shares(L):
    """(meridional, sagittal) share of the stop open at 0.7 field, then at the corner, for this lens."""
    b = np.array(O.pupil_scale(0.7) + O.pupil_scale(1.0)); v = VIG_LONG
    w = float(np.clip(math.log(max(L.f, 1e-9) / v['f'][0]) / math.log(v['f'][1] / v['f'][0]), 0, 1))
    u = float(np.clip((L.fno - v['fno'][0]) / (v['fno'][1] - v['fno'][0]), 0, 1))
    return b + w * (np.array(v['fast']) + u * (np.array(v['slow']) - np.array(v['fast'])) - b)


def _vig(L, q):
    """(VCX, VCY): fraction of the pupil cut from each side at field fraction q."""
    m7, s7, mc, sc = _shares(L)
    sm, ss = np.interp(q, [0, 0.7, 1], [1, m7, mc]), np.interp(q, [0, 0.7, 1], [1, s7, sc]); return 1 - float(ss), 1 - float(sm)


def _aim(L):
    return 2 if L.hf > 20 else 0                              # ray aiming Real / off


def surfaces(L, p=None):
    """List of dict(r (mm or None = flat), t (mm to next), glass (or ''), sd (semi-diameter), fixed (sd from the
    prescription), stop (bool)), object excluded."""
    H, _ = L.clear_apertures(); out = []; S = len(L.c)
    gl = {e['front']: e['glass'] for e in L.el}
    given = {}
    for e, ab in zip(L.el, (p or {}).get('clear_semi_diam_mm') or []):        # [front, back] per element; a joint takes the larger
        for j, a in zip((e['front'], e['back']), ab):
            given[j] = max(given.get(j, 0.0), float(a))
    for s in range(S):
        t = float(L.d[s]) if s < S - 1 else float(L.d[s] + L.dz)
        fixed = s in given and s != L.stop
        out.append(dict(r=(None if abs(L.c[s]) < 1e-12 else 1.0 / float(L.c[s])), t=t, glass=gl.get(s, ''), sd=given[s] if fixed else float(H[s]),
                        fixed=fixed, stop=(s == L.stop)))
    return out


def to_zmx(p, L):
    S = surfaces(L, p); name = (p.get('name') or 'lens').replace('"', "'")
    lines = ['VERS 190513 80 123457 L123457', 'MODE SEQ', f'NAME {name}', 'NOTE 0 Exported by the lens design GUI ' + time.strftime('%Y-%m-%d'),
             'PFIL 0 0 0', 'UNIT MM X W X CM MR CPMM', f'ENPD {L.f / L.fno:.6f}', 'ENVD 2.0E+1 1 0', 'GFAC 0 0', 'GCAT SCHOTT',
             f'RAIM 0 {_aim(L)} 1 1 0 0 0 0 0', 'PUSH 0 0 0 0 0 0', 'SDMA 0 1 0', f'FTYP 0 0 {len(FIELDS)} 3 0 0 0',
             'ROPD 2', 'PICB 1', 'XFLN ' + ' '.join('0' for _ in FIELDS), 'YFLN ' + ' '.join(f'{L.hf * q:.6f}' for q in FIELDS),
             'FWGN ' + ' '.join('1' for _ in FIELDS),
             'VDXN ' + ' '.join('0' for _ in FIELDS), 'VDYN ' + ' '.join('0' for _ in FIELDS),
             'VCXN ' + ' '.join(f'{_vig(L, q)[0]:.4f}' for q in FIELDS), 'VCYN ' + ' '.join(f'{_vig(L, q)[1]:.4f}' for q in FIELDS),
             'VANN ' + ' '.join('0' for _ in FIELDS),
             'WAVM 1 0.4861327 1', 'WAVM 2 0.5875618 2', 'WAVM 3 0.6562725 1', 'PWAV 2', 'POLS 1 0 1 0 0 1 0',
             'SURF 0', '  TYPE STANDARD', '  CURV 0.0 0 0 0 0 ""', '  DISZ INFINITY']
    for i, s in enumerate(S):
        lines += [f'SURF {i + 1}']
        if s['stop']: lines.append('  STOP')
        lines += ['  TYPE STANDARD', f'  CURV {0.0 if s["r"] is None else 1.0 / s["r"]:.12E} 0 0 0 0 ""']
        if s['glass']:
            g = O.glass_of(s['glass']); lines.append(f'  GLAS ___BLANK 1 0 {g["nd"]:.6f} {g["vd"]:.4f} 0 0 0 0 0 0' if g.get('model') else f'  GLAS {g["name"]} 0 0 {g["nd"]:.6f} {g["vd"]:.4f} 0 0 0 0 0 0')
        lines += [f'  DISZ {s["t"]:.6f}', f'  DIAM {s["sd"]:.6f} {1 if s["fixed"] else 0} 0 0 1 ""']
        if i == len(S) - 1: lines.append('  COMM "to the image plane (GUI focus)"')
    lines += [f'SURF {len(S) + 1}', '  TYPE STANDARD', '  CURV 0.0 0 0 0 0 ""', '  DISZ 0', f'  DIAM {L.f * math.tan(math.radians(L.hf)):.6f} 0 0 0 1 ""']
    return '\n'.join(lines) + '\n'


def _cv_glass(name):
    g = O.glass_of(name)
    if g.get('model'): return f'{(g["nd"] - 1) * 1e6:.0f}.{g["vd"] * 100:.0f}'   # CODE V glass code: (n-1) and v digits
    return name.replace('-', '').replace(' ', '') + '_SCHOTT'


def to_seq(p, L):
    S = surfaces(L, p); name = (p.get('name') or 'lens').replace("'", '')[:70]
    ys = ' '.join(f'{L.hf * q:.5f}' for q in FIELDS)
    vux = ' '.join(f'{_vig(L, q)[0]:.4f}' for q in FIELDS); vuy = ' '.join(f'{_vig(L, q)[1]:.4f}' for q in FIELDS)
    lines = ['RDM;LEN', f"TITLE '{name}'", f'EPD {L.f / L.fno:.6f}', 'DIM M', 'WL 656.27 587.56 486.13', 'WTW 1 2 1', 'REF 2', 'INI ', 'XAN ' + ' '.join('0' for _ in FIELDS),
             f'YAN {ys}', f'VUX {vux}', f'VLX {vux}', f'VUY {vuy}', f'VLY {vuy}', 'SO 0.0 1e+20']
    for s in S:
        r = 0.0 if s['r'] is None else s['r']; g = _cv_glass(s['glass']) if s['glass'] else ''
        lines.append(f'S {r:.6f} {s["t"]:.6f} {g}'.rstrip())
        if s['stop']: lines.append('STO')
        lines.append(f'CIR {s["sd"]:.6f}')
    lines += ['SI 0.0 0.0', 'GO']
    return '\n'.join(lines) + '\n'


def to_txt(p, L, analysis=None):
    S = surfaces(L, p); hd = f"{p.get('name') or 'lens'}\n{L.f:g} mm f/{L.fno:g}, half field {L.hf:.2f} deg, entrance pupil {L.f / L.fno:.3f} mm\n"
    hd += 'Object at infinity. Wavelengths d 587.56 / F 486.13 / C 656.27 nm, weights 2:1:1. Radii, thicknesses, semi-diameters in mm.\n'
    hd += ('Semi-diameters = the prescription\'s clear apertures. ' if p.get('clear_semi_diam_mm') else 'Semi-diameters = the GUI\'s clear apertures, sized for paraxial pupils (0.7 field 0.75 x 1, corner 0.45 x 0.8). ')
    hd += 'Last thickness = to the image plane at the GUI focus.\n\n'
    rows = [f'{"surf":>4} {"radius":>12} {"thickness":>10} {"glass":>10} {"nd":>8} {"vd":>6} {"semi-diam":>9}']
    for i, s in enumerate(S):
        g = O.glass_of(s['glass']) if s['glass'] else None
        rad = 'flat' if s['r'] is None else '%.4f' % s['r']; lab = 'STO' if s['stop'] else str(i + 1)
        gn, nd, vd = (g['name'], '%.5f' % g['nd'], '%.2f' % g['vd']) if g else ('', '', '')
        rows.append('%4s %12s %10.4f %10s %8s %6s %9.3f' % (lab, rad, s['t'], gn, nd, vd, s['sd']))
    out = hd + '\n'.join(rows) + '\n'
    if p.get('notes'): out += '\nReviewer notes:\n' + p['notes'] + '\n'
    return out
