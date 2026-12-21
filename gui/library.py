"""Lens library for the GUI: token rows (lens.tokens layout, as in found14.npz / the lookjob15 bank) to prescriptions,
and the bundled sample sets. numpy only.

Token fields (lens.tokens.TOKEN_FIELDS): kind (1 element, 2 stop, 0 pad), c_front, c_back, thick, space, cem, nd, vd,
glass (catalogue index), dpgf. Model units (focal length about 1); scaled here to the spec's focal length.
"""
import glob, json, math, os
import numpy as np
import optics as O

HERE = os.path.dirname(os.path.abspath(__file__))
KIND, CF, CB, TH, SP, CEM, ND, VD, GL, DP = range(10)


def tokens_to_prescription(tok, S, name='', extra=None):
    """One token row (L, 10) and spec S (f, f-number, half field, bf lo, bf hi) -> prescription dict (mm)."""
    r = np.asarray(tok, float); r = r[r[:, KIND] != 0]; seq = []
    for i, t in enumerate(r):
        last = i == len(r) - 1
        if int(round(t[KIND])) == 2:
            it = {'stop': True}
            if not last: it['air_after'] = float(t[SP])
            seq.append(it); continue
        g = O.CAT[int(round(t[GL]))]['name'] if t[GL] >= 0 else _nearest_glass(t[ND], t[VD])
        it = {'radius_front': None if abs(t[CF]) < 1e-12 else 1.0 / t[CF], 'radius_back': None if abs(t[CB]) < 1e-12 else 1.0 / t[CB],
              'thickness': float(t[TH]), 'glass': g}
        if t[CEM] > 0.5 and not last: it['cemented_to_next'] = True
        elif not last: it['air_after'] = float(t[SP])
        seq.append(it)
    S = np.asarray(S, float)
    p = dict(name=name, focal_length=float(S[0]), f_number=float(round(S[1], 3)), half_field_deg=float(S[2]),
             back_focus_min=float(S[3]) if len(S) > 3 else 15.0, back_focus_max=(None if len(S) < 5 or S[4] >= 1e8 else float(S[4])), sequence=seq)
    # scale to the focal length (tokens are in model units): build, then write back in mm
    L = O.Lens(p); p2 = L.prescription(); p2.update(extra or {})
    p2['layout'] = layout_name(p2)
    return p2


def _nearest_glass(nd, vd):
    d = [((g['nd'] - nd) / 0.02) ** 2 + ((g['vd'] - vd) / 2.0) ** 2 for g in O.CAT]; return O.CAT[int(np.argmin(d))]['name']


def layout_name(p):
    """Layout in the package's letters: elements A, B, ...; joined letters are cemented; | is the stop."""
    out = []; k = 0; cur = ''
    for it in p['sequence']:
        if it.get('stop'):
            if cur: out.append(cur); cur = ''
            out.append('|'); continue
        cur += chr(ord('A') + k); k += 1
        if not it.get('cemented_to_next'): out.append(cur); cur = ''
    if cur: out.append(cur)
    return ' '.join(out)


def load_samples():
    """Bundled sample lenses: list of prescription dicts with a 'name' and a 'group'."""
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, 'samples', '*.json'))):
        d = json.load(open(f, encoding='utf-8'))
        items = d if isinstance(d, list) else (list(d.values()) if 'sequence' not in d else [d])
        for p in items:
            p = dict(p); p.setdefault('group', os.path.splitext(os.path.basename(f))[0]); p.setdefault('name', p['group'])
            out.append(p)
    return out


def load_npz(path, limit=None):
    """Lazily usable index of a found*.npz (tok, S, headroom, N): returns dict with arrays and a getter."""
    z = np.load(path, allow_pickle=False); n = len(z['tok']) if limit is None else min(limit, len(z['tok']))
    return dict(path=path, tok=z['tok'][:n], S=z['S'][:n], N=z['N'][:n], headroom=z['headroom'][:n] if 'headroom' in z.files else np.zeros(n),
                index=z['index'][:n] if 'index' in z.files else np.zeros(n))


def load_real(include_private=False):
    """Real reference lenses: the patent examples read and checked by the patent fetcher (public record, samples_public/).
    Back-focus floor 0 for these (their own spec has none). include_private is kept for older callers and ignored."""
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, 'samples_public', '*.npz'))):
        z = np.load(f, allow_pickle=False)
        for i in range(len(z['N'])):
            if 'verdict' in z.files and str(z['verdict'][i]) != 'verified': continue
            try:
                S = [float(z['f'][i]), float(z['fno'][i]), float(z['hf'][i]), 0.0, 1e9]
                p = tokens_to_prescription(z['tokens'][i], S, name=f"{z['id'][i]} {str(z['assignee'][i])[:30]}: {z['title'][i]}"[:110],
                                           extra=dict(group='Real: patent examples (public record, OCR, checked)', source=str(z['source'][i]), real=True))
                out.append(p)
            except Exception:
                continue
    out.sort(key=lambda p: (p['group'], p['focal_length'], p['f_number']))
    return out
