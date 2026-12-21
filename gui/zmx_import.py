"""Read a Zemax OpticStudio sequential lens file (.zmx) into a GUI prescription.

Handles files saved by OpticStudio itself as well as the GUI's own exports:
- encoding: UTF-16 (with BOM, as OpticStudio saves), UTF-8 or Latin-1;
- lens units MM / CM / IN / METER (converted to mm);
- aperture: ENPD (entrance pupil diameter), FNUM (image-space F/#), else from the stop's semi-diameter (paraxial);
- fields: FTYP 0 (angle) uses the largest YFLN / XFLN; FTYP 2 / 3 (image height) converts through the focal length;
  otherwise the full-frame half diagonal (21.63 mm);
- surfaces: STANDARD (EVENASPH etc. read as their base sphere, with a warning when a conic or aspheric term is set),
  CURV, DISZ, GLAS, STOP, DIAM; dummy air surfaces are merged into the air space around them;
- glass: SCHOTT names in the GUI's catalogue are used as is; any other glass (other makers, model glass) is replaced by
  the catalogue glass nearest in (nd, vd), read from the GLAS line, and the replacement is listed in `notes`.
Not supported (refused with a reason): mirrors, coordinate breaks, tilts/decentres, finite object distance, gradient or
non-sequential surfaces.
"""
import math, re
import numpy as np
import optics as O

UNITS = {'MM': 1.0, 'CM': 10.0, 'IN': 25.4, 'METER': 1000.0, 'M': 1000.0}
FF_HALF_DIAG = 21.63


def _decode(raw):
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'): return raw.decode('utf-16')
    if len(raw) > 4 and raw[1:2] == b'\x00' and raw[3:4] == b'\x00': return raw.decode('utf-16-le')   # UTF-16 LE, no BOM
    if raw[:3] == b'\xef\xbb\xbf': return raw[3:].decode('utf-8')
    try: return raw.decode('utf-8')
    except UnicodeDecodeError: return raw.decode('latin-1')


def _num(s, default=0.0):
    try: return float(s)
    except (TypeError, ValueError):
        return math.inf if str(s).upper().startswith('INF') else default


def _nearest_glass(nd, vd, exclude_cut=False):
    best = None
    for g in O.CAT:
        if exclude_cut and (g['nd'] >= 1.845 or g['name'].startswith('P-')): continue
        d = ((g['nd'] - nd) / 0.01) ** 2 + ((g['vd'] - vd) / 1.0) ** 2
        if best is None or d < best[0]: best = (d, g)
    return best[1]


def parse(raw, name_hint='lens'):
    """(prescription dict, notes list). raw: the file's bytes (or text)."""
    if isinstance(raw, (bytes, bytearray)) and (b'ZDA v' in raw[:4096] or 'LayoutRoot'.encode('utf-16-le') in raw[:4096]):
        raise ValueError('this is an OpticStudio .ZDA file, which only stores the window layout (open analysis windows), '
                         'not the lens. Open the lens in OpticStudio and use File > Save As... to save the .zmx, then load that.')
    if isinstance(raw, (bytes, bytearray)) and raw[:2] == b'PK':
        raise ValueError('this looks like a .ZAR archive: unpack it in OpticStudio (File > Load Archive) and load the .zmx inside.')
    text = _decode(raw) if isinstance(raw, (bytes, bytearray)) else raw
    notes = []; unit = 1.0; enpd = fnum = None; float_stop = False; ftyp = 0; xf = []; yf = []; name = None
    surfs = []; cur = None
    for line in text.splitlines():
        t = line.strip()
        if not t: continue
        tok = t.split(); key = tok[0].upper()
        if key == 'SURF':
            cur = dict(n=int(_num(tok[1], len(surfs))), type='STANDARD', c=0.0, t=0.0, glass=None, nd=None, vd=None, stop=False, sd=None, conic=0.0, parm={})
            surfs.append(cur); continue
        if key in ('UNIT', 'ENPD', 'FNUM', 'FLOA', 'OBNA', 'OBSN', 'FTYP', 'XFLN', 'YFLN', 'NAME'):   # system lines
            if key == 'UNIT' and len(tok) > 1: unit = UNITS.get(tok[1].upper(), 1.0)
            elif key == 'ENPD' and len(tok) > 1: enpd = _num(tok[1])
            elif key == 'FNUM' and len(tok) > 1: fnum = _num(tok[1])
            elif key == 'FLOA': float_stop = True
            elif key in ('OBNA', 'OBSN'): notes.append('aperture given as object-space NA: read from the stop size instead')
            elif key == 'FTYP' and len(tok) > 1: ftyp = int(_num(tok[1]))
            elif key == 'XFLN': xf = [_num(v) for v in tok[1:]]
            elif key == 'YFLN': yf = [_num(v) for v in tok[1:]]
            elif key == 'NAME' and len(tok) > 1: name = t[5:].strip().strip('"')
            continue
        if cur is None: continue
        if key == 'TYPE': cur['type'] = tok[1].upper() if len(tok) > 1 else 'STANDARD'
        elif key == 'CURV': cur['c'] = _num(tok[1])
        elif key == 'DISZ': cur['t'] = _num(tok[1])
        elif key == 'GLAS':
            cur['glass'] = tok[1] if len(tok) > 1 else None
            if len(tok) > 5: cur['nd'], cur['vd'] = _num(tok[4], None), _num(tok[5], None)
            if len(tok) > 2 and tok[2] == '1': cur['model'] = True
        elif key == 'STOP': cur['stop'] = True
        elif key == 'DIAM': cur['sd'] = _num(tok[1], None)
        elif key == 'CONI': cur['conic'] = _num(tok[1])
        elif key == 'PARM' and len(tok) > 2: cur['parm'][int(_num(tok[1]))] = _num(tok[2])
        # MIRR is written on every surface by OpticStudio (mirror substrate settings); a mirror is GLAS MIRROR
    if len(surfs) < 3: raise ValueError('no sequential surfaces found (is this a .zmx lens file?)')
    obj, img, S = surfs[0], surfs[-1], surfs[1:-1]
    if math.isfinite(obj['t']) and obj['t'] < 1e8: raise ValueError(f'object at {obj["t"] * unit:g} mm: only an object at infinity is supported')
    asph = []
    for s in S:
        if s['type'] in ('COORDBRK',) or s.get('mirror') or (s['glass'] or '').upper() == 'MIRROR':
            raise ValueError(f'surface {s["n"]}: {s["type"] if s["type"] == "COORDBRK" else "mirror"} not supported (spherical refracting lenses only)')
        if s['type'] not in ('STANDARD', 'EVENASPH', 'ODDASPH', 'TOROIDAL', 'BICONICX'):
            raise ValueError(f'surface {s["n"]}: type {s["type"]} not supported')
        if abs(s['conic']) > 1e-9 or any(abs(v) > 0 for k, v in s['parm'].items() if s['type'] != 'STANDARD'): asph.append(s['n'])
        s['c'] /= unit; s['t'] *= unit
        if s['sd'] is not None: s['sd'] *= unit
    if asph: notes.append(f'surfaces {", ".join(map(str, asph))} have a conic or aspheric terms: read as their base spheres')
    # glass names -> catalogue
    gmap = {}
    for s in S:
        g = s['glass']
        if not g: continue
        if g.upper() in O.GLASS and not s.get('model'): s['gname'] = O.GLASS[g.upper()]['name']; continue
        if s['nd'] is None or not s['nd']: raise ValueError(f'surface {s["n"]}: glass {g} is not in the catalogue and the file gives no nd / vd')
        # a model glass (Zemax ___BLANK / "Model" solve) or a catalogue glass we lack: keep its nd and vd as a model glass
        h = O.glass_of(O.model_glass_name(s['nd'], s['vd'] or 50.0)); s['gname'] = h['name']
        what = 'model glass' if (s.get('model') or g.startswith('___')) else f'{g} (not in our catalogue)'
        gmap[g, h['name']] = f'{what} kept as nd {h["nd"]:.4f}, vd {h["vd"]:.2f} (dispersion shape from {h["like"]})'
    notes += list(gmap.values())
    # surfaces -> sequence
    seq = []; i = 0; n = len(S); stop_seen = False
    def r_of(c): return None if abs(c) < 1e-12 else 1.0 / c
    def air_from(j):
        """Air after surface j (which faces air): its thickness plus following dummy air surfaces; returns (air, next index)."""
        a = S[j]['t']; k = j + 1
        while k < n and not S[k]['glass'] and not S[k]['stop']:
            a += S[k]['t']; k += 1
        return a, k
    while i < n:
        s = S[i]
        if not s['glass']:                                  # an air surface not belonging to an element: stop or dummy
            if s['stop']:
                a, k = air_from(i); seq.append({'stop': True, 'air_after': a}); stop_seen = True; i = k; continue
            if seq and not seq[-1].get('stop'): seq[-1]['air_after'] = seq[-1].get('air_after', 0.0) + s['t']
            elif seq: seq[-1]['air_after'] += s['t']
            i += 1; continue
        if s['stop'] and not (seq and seq[-1].get('cemented_to_next')):   # stop on an element's front surface
            seq.append({'stop': True, 'air_after': 0.0}); stop_seen = True
        elif s['stop']:                                     # stop on a cemented joint: in front of that group
            g0 = len(seq) - 1
            while g0 > 0 and seq[g0 - 1].get('cemented_to_next'): g0 -= 1
            seq.insert(g0, {'stop': True, 'air_after': 0.0}); stop_seen = True
            notes.append(f'stop on cemented surface {s["n"]}: placed in front of that cemented group')
        el = dict(radius_front=r_of(s['c']), thickness=s['t'], glass=s['gname'])
        if i + 1 >= n: raise ValueError('the last glass has no back surface before the image')
        b = S[i + 1]; el['radius_back'] = r_of(b['c'])
        if b['glass']:
            el['cemented_to_next'] = True; seq.append(el); i += 1; continue
        if b['stop']:                                       # stop on the element's back surface
            el['air_after'] = 0.0; seq.append(el); a, k = air_from(i + 1); seq.append({'stop': True, 'air_after': a}); stop_seen = True; i = k; continue
        a, k = air_from(i + 1); el['air_after'] = a; seq.append(el); i = k
    if not stop_seen: raise ValueError('no aperture stop (STOP) in the file')
    while seq and seq[-1].get('stop'): seq.pop(); notes.append('stop behind the last element dropped')
    if seq and 'air_after' in seq[-1]: seq[-1].pop('air_after')       # the last air is the back focus (refound by the GUI)
    p = dict(name=name or name_hint, focal_length=50.0, f_number=4.0, sequence=seq, back_focus_min=15.0, source='zemax')
    # focal length, aperture, field
    L = O.Lens(dict(p, half_field_deg=10.0), rescale=False); f, bfl = L.efl_bfl()
    if not (f > 0): raise ValueError(f'focal length {f:.3g} mm: not a positive (imaging) lens')
    if enpd and not float_stop: fno = f / enpd
    elif fnum: fno = fnum
    else:
        st = next((s for s in S if s['stop']), None)
        if st is None or not st['sd']: raise ValueError('no aperture: the file has no ENPD / FNUM and no stop semi-diameter')
        y, u = 1.0, 0.0; nb = 1.0                          # paraxial marginal ray from infinity, height 1 at the front
        for s in S:
            if s is st: break
            na = O.glass_of(s['gname'])['nd'] if s['glass'] else 1.0
            u = (nb * u - y * s['c'] * (na - nb)) / na; y = y + s['t'] * u; nb = na
        fno = f / (2 * st['sd'] / abs(y)); notes.append(f'f-number from the stop semi-diameter: f/{fno:.2f}')
    fv = [abs(v) for v in xf + yf if math.isfinite(v)]
    if ftyp == 0 and fv and max(fv) > 0: hf = max(fv)
    elif ftyp in (2, 3) and fv and max(fv) > 0: hf = math.degrees(math.atan(max(fv) * unit / f))
    else:
        hf = math.degrees(math.atan(FF_HALF_DIAG / f)); notes.append(f'no usable field in the file: full-frame half field {hf:.2f} deg')
    p.update(focal_length=round(float(f), 6), f_number=round(float(fno), 4), half_field_deg=round(float(hf), 4))
    p['zemax_back_focus'] = round(float(S[-1]['t']), 4)
    return p, notes
