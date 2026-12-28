"""Plain interface to the package: a lens as a prescription in millimetres (a dict or a JSON file), checked with the
package's ray tracer and design rules, drawn, and (with a trained network) proposed for a spec.

    from lens import api
    lens = api.load('examples/double_gauss_6.json')
    report = api.check(lens)              # valid / look-level / good, every check with its value and limit
    api.draw(lens, 'lens.png')

A prescription (see examples/) lists the elements front to back and the aperture stop where it stands:

    {"focal_length": 50, "f_number": 2.0,                  # mm; the lens is scaled to this focal length
     "half_field_deg": 23.4,                                # optional: full frame (21.63 mm image half-diagonal)
     "back_focus_min": 20, "back_focus_max": null,          # optional (mm); 20 by default
     "sequence": [
        {"radius_front": 31.2, "radius_back": 150.0, "thickness": 5.0, "glass": "N-LAK9", "air_after": 0.5},
        {"radius_front": 20.1, "radius_back": -60.3, "thickness": 6.0, "glass": "N-SSK8", "cemented_to_next": true},
        {"radius_front": -60.3, "radius_back": 15.2, "thickness": 1.5, "glass": "SF5", "air_after": 5.0},
        {"stop": true, "air_after": 6.0},
        ...]}

Radii in mm (positive: centre of curvature behind the surface; null for flat); thickness and air in mm. The last air
space is not needed: the image sits at the paraxial focus. A glass is a name from the catalogue (`python -m lens glasses`)
or {"nd": ..., "vd": ...}, which takes the nearest catalogue glass. Only spherical surfaces; 3 to 14 elements (the networks propose 4 to 14).

Set TESSAR_DEVICE (cpu / cuda) before the first import from `lens` to choose the device; by default this module picks
cuda when available. Everything is traced in float64."""
import os
os.environ.setdefault('LENS_GLASS', 'lj11')
if 'TESSAR_DEVICE' not in os.environ:
    try:
        import torch as _t; os.environ['TESSAR_DEVICE'] = 'cuda' if _t.cuda.is_available() else 'cpu'
    except ImportError:
        os.environ['TESSAR_DEVICE'] = 'cpu'
import json, math
from dataclasses import dataclass, field
import numpy as np
from lens import glass as TG, models, specs as PL, draw as DR, tokens as TK, pipeline as PIPE

BAR = 'lj17fadi'       # default rules (v0.11): lj17 with the aberration profile, the dense inner field and fast-wide limits;
                       # 'lj17rfadi' adds the relative-illumination floor; older rule sets stay available (bar='lj14r', ...)
_BY_NAME = {g['name'].upper(): i for i, g in enumerate(TG.CAT)}
MTF_LABELS = ('axis tangential', 'axis sagittal', '0.7 field tangential', '0.7 field sagittal', 'corner tangential', 'corner sagittal')


@dataclass
class Lens:
    """A lens of the package's N-element model: variables X, glasses G (catalogue indices), layout T, spec S =
    (focal length mm, f-number, half field deg, back focus min mm, back focus max mm)."""
    N: int
    X: np.ndarray
    G: np.ndarray
    T: int
    S: np.ndarray
    name: str = ''
    notes: list = field(default_factory=list)

    @property
    def layout(self):
        """Layout in letters: elements A, B, ... ; joined letters are cemented; | is the stop."""
        return models.get(self.N).NAMES[int(self.T)]

    def prescription(self, *, full_precision=False):
        return to_prescription(self, full_precision=full_precision)


def _model(N, bar):
    F = models.get(N); C = models.criteria(N); F.set_bar(bar); return F, C


def _glass(spec, notes):
    if isinstance(spec, str):
        g = _BY_NAME.get(spec.strip().upper())
        if g is None: raise ValueError(f'unknown glass {spec!r}: see `python -m lens glasses`, or give {{"nd": ..., "vd": ...}}')
    else:
        g = int(TG.snap_glass(np.array([[float(spec['nd']), float(spec['vd'])]]))[0])
        notes.append(f'glass nd {spec["nd"]}, vd {spec["vd"]} -> {TG.CAT[g]["name"]} (nd {TG.NDVD[g, 0]:.4f}, vd {TG.NDVD[g, 1]:.1f})')
    if TG.CUT[g]: notes.append(f'{TG.CAT[g]["name"]} is outside the glass set the search uses (nd >= {TG.ND_MAX} or a moulding glass)')
    return g


def _curv(r):
    if r is None or (isinstance(r, str) and r.lower() in ('flat', 'inf', 'infinity')): return 0.0
    r = float(r); return 0.0 if math.isinf(r) else 1.0 / r


def from_prescription(p):
    """Lens from a prescription dict (see the module docstring)."""
    notes = []; f = float(p['focal_length']); fno = float(p['f_number'])
    hf = float(p['half_field_deg']) if p.get('half_field_deg') is not None else float(PL.hf_of(f))
    bf_lo = float(p['back_focus_min']) if p.get('back_focus_min') is not None else float(models.get(4).BF_MIN_MM)
    bf_hi = float(p['back_focus_max']) if p.get('back_focus_max') is not None else 1e9
    rows = []; seq = p['sequence']
    for k, it in enumerate(seq):
        r = np.zeros(TK.NF)
        if it.get('stop'):
            r[TK.K['kind']] = TK.STOP; r[TK.K['space']] = float(it.get('air_after') or 0.0) if k < len(seq) - 1 else 0.0
        else:
            r[TK.K['kind']] = TK.ELEM; r[TK.K['c_front']] = _curv(it.get('radius_front')); r[TK.K['c_back']] = _curv(it.get('radius_back'))
            r[TK.K['thick']] = float(it['thickness']); g = _glass(it['glass'], notes)
            r[TK.K['glass']] = g; r[TK.K['nd']], r[TK.K['vd']] = TG.NDVD[g]; r[TK.K['dpgf']] = TG.DPGF[g]
            if it.get('cemented_to_next'):
                nxt = seq[k + 1] if k + 1 < len(seq) else {}
                if nxt.get('stop') or not nxt: raise ValueError(f'element {k + 1} is cemented to a stop or to nothing')
                if abs(_curv(nxt.get('radius_front')) - r[TK.K['c_back']]) > 1e-6 * max(1.0, abs(r[TK.K['c_back']])):
                    notes.append(f'cemented joint after element {k + 1}: the radii differ; the back radius of element {k + 1} is used')
                r[TK.K['cem']] = 1
            elif k < len(seq) - 1:
                r[TK.K['space']] = float(it.get('air_after') or 0.0)
        rows.append(r)
    tok = np.array(rows)
    if (tok[:, TK.K['thick']][tok[:, TK.K['kind']] == TK.ELEM] <= 0).any(): raise ValueError('every element needs a positive thickness')
    try:
        (X, G, T, _), = TK.from_tokens(tok[None]).values()
    except KeyError:
        raise ValueError('this arrangement of cemented groups and stop is not one of the model\'s layouts')
    N = int(TK.structure(tok)[0])
    if N not in range(models.N_MIN, models.N_MAX + 1): raise ValueError(f'{N} elements: the model covers {models.N_MIN} to {models.N_MAX}')
    return Lens(N, X[0], G[0], int(T[0]), np.array([f, fno, hf, bf_lo, bf_hi]), name=str(p.get('name', '')), notes=notes)


def load(path):
    """Lens from a prescription JSON file."""
    return from_prescription(json.load(open(path)))


def to_prescription(lens, *, full_precision=False):
    """Geometry scaled to the requested focal length in mm, with paraxial back focus.
    Full precision also evaluates the Network 19 real-light apertures (1024 rays).
    """
    def number(value):
        return float(value) if full_precision else round(float(value), 4)

    def _r(c):
        return None if abs(c) < 1e-12 else number(1.0 / float(c))

    F = models.get(lens.N); curv, thick, n, stop, zep = DR.built(F, lens.X, lens.G, lens.T, lens.S); L = F.LAYOUTS[int(lens.T)][0]
    seq = []; s = 0
    while s < len(L) - 1 or (s == len(L) - 1 and L[s][0] is None):
        c_, th, m = L[s]
        if c_ is None:
            item = {'stop': True}
            if s < len(L) - 1: item['air_after'] = number(thick[s])
            seq.append(item); s += 1; continue
        if m < 0: s += 1; continue
        g = TG.CAT[int(lens.G[m])]
        el = {'radius_front': _r(curv[s]), 'radius_back': _r(curv[s + 1]), 'thickness': number(thick[s]), 'glass': g['name']}
        if L[s + 1][2] >= 0: el['cemented_to_next'] = True; seq.append(el); s += 1; continue
        if s + 1 < len(L) - 1 or L[s + 1][0] is None: el['air_after'] = number(thick[s + 1])
        seq.append(el); s += 2
    f, fno, hf, lo, hi = (float(v) for v in lens.S)
    result = dict(name=lens.name, focal_length=f, f_number=fno, half_field_deg=number(hf), back_focus_min=lo, back_focus_max=None if hi >= 1e8 else hi,
                  layout=lens.layout, sequence=seq, back_focus=number(thick[-1]))
    if full_precision:
        o = F.evaluate(np.asarray(lens.X)[None], np.asarray(lens.G)[None], np.array([lens.T]),
                       np.asarray(lens.S)[None], nray=1024, aperture_bar='lj19bfadi')
        next(item for item in seq if item.get('stop'))['radius_mm'] = float(o['stop_radius_mm'][0])
        front, back = ((o[key][0] * f).tolist() for key in ('el_h1', 'el_h2'))
        result['clear_semi_diam_mm'] = [[a, b] for a, b in zip(front, back)]
    return result


def rule_names(F, t, spec):
    """Names of the rule margins of F.evaluate for layout t, in column order."""
    L, stop = F.LAYOUTS[int(t)]; names = []
    for s in range(len(L) - 1):
        m = L[s][2]
        if m >= 0: names.append(f'element {m + 1}: centre and edge thickness')
        elif s in (stop - 1, stop): names.append('air space at the stop: iris clearance')
        else: names.append(f'air space after surface {s + 1}: centre and edge clearance')
    names += ['surfaces not steeper than a hemisphere over their aperture', 'positive focal length', 'back focus at least the minimum',
              'overall length', 'thickest element', 'every element has optical power']
    if F.BAR.get('manuf'): names += ['surface steepness for manufacture', 'edge thickness at the mounting diameter', 'diameter to centre thickness']
    if len(spec) >= 5: names.append('back focus at most the maximum')
    names += ['(unused)'] * (F.NMARG - len(names))
    if F.BAR.get('ri'): names.append('relative illumination at least the floor')
    return names


def check(lens, nray=1024, bar=BAR, sound=False):
    """Every check of the bar on one lens: level ('good', 'look', 'valid' or 'invalid'), MTF figures, colour,
    distortion, relative illumination, geometry, and the rules it fails. The sound-form check (thickness index at most
    0.60, thickest element at most 0.25 x max(f, 47.6 mm)) is always reported; with sound=True (network 19's verdict,
    bar 'lj19bfadi') good and look-level also need it."""
    F, C = _model(lens.N, bar); S = np.asarray(lens.S, float)[None]
    o = F.evaluate(np.asarray(lens.X, float)[None], np.asarray(lens.G)[None], np.array([int(lens.T)]), S, nray=nray)
    np_ = lambda v: v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
    valid = bool(np_(o['valid'])[0]); rays = bool(np_(o['rays_ok'])[0])
    good = bool(np_(C._parts(o, C.FLOOR_STRICT, None, None, None)[1])[0]) and valid
    look = bool(np_(C._parts(o, C.FLOOR_LOOK, None, None, None)[1])[0]) and valid
    ms = np_(F.mtf_score(o))[0]; fg, lg, ag, dg = C.limits(C.FLOOR_STRICT); fl, ll, al, dl = C.limits(C.FLOOR_LOOK)
    fg, fl = np_(fg), np_(fl)
    if F.BAR.get('cells'): fg, fl = np_(F.mtf_floors(o, C.FLOOR_STRICT))[0], np_(F.mtf_floors(o, C.FLOOR_LOOK))[0]   # per-lens floors (fast wide limits)
    checks = [dict(check=f'MTF figure, {k}', value=float(ms[i]), good_at_least=float(fg[i]), look_at_least=float(fl[i])) for i, k in enumerate(MTF_LABELS)]
    if F.BAR.get('field9'):
        m9, g9, l9 = np_(F.mtf9_score(o))[0], np_(F.mtf9_floors(o, C.FLOOR_STRICT))[0], np_(F.mtf9_floors(o, C.FLOOR_LOOK))[0]
        checks += [dict(check=f'MTF figure, 0.9 field {k}', value=float(m9[i]), good_at_least=float(g9[i]), look_at_least=float(l9[i])) for i, k in enumerate(('tangential', 'sagittal')[:len(m9)])]
    lat = np_(o['lat_colour_um'])[0]
    checks += [dict(check=f'lateral colour, {k} (um)', value=float(lat[i]), good_at_most=float(lg), look_at_most=float(ll)) for i, k in enumerate(('0.7 field', 'corner'))]
    if F.BAR.get('ax_um') is not None:
        au = F.BAR['ax_um']; checks.append(dict(check='axial colour (um)', value=float(np_(o['axial_colour_um'])[0]),
                                                good_at_most=float(au[C.level(C.FLOOR_STRICT)]), look_at_most=float(au[C.level(C.FLOOR_LOOK)])))
    checks.append(dict(check='distortion (%)', value=100 * float(np_(o['desc'])[0, 5]), good_within=100 * float(dg), look_within=100 * float(dl)))
    M = np_(o['margins'])[0]; names = rule_names(F, lens.T, lens.S)
    failed = [dict(rule=names[i] if i < len(names) else f'rule {i}', margin=float(M[i])) for i in np.flatnonzero(M < 0)]
    tix = float(np_(o['tix'])[0]) if 'tix' in o else float('nan')
    sf = bool(np.nan_to_num(tix, nan=9.0) <= PIPE.TIX_MAX) and not bool(PIPE.thick_over(lens.N, np.asarray(lens.X, float)[None], np.asarray(lens.G)[None], np.array([int(lens.T)]), S)[0])
    if sound: good, look = good and sf, look and sf
    rep = dict(level='good' if good else 'look' if look else 'valid' if valid else 'invalid', rays_traced=rays, bar=bar, rays_per_field=nray,
               layout=lens.layout, elements=lens.N, spec=dict(focal_length=float(S[0, 0]), f_number=float(S[0, 1]), half_field_deg=float(S[0, 2])),
               mtf_headroom=float(PIPE.headroom(F, C, o)[0]), checks=checks, failed_rules=failed,
               back_focus_mm=float(np_(o['bf_mm'])[0]), length_mm=float(np_(o['track_f'])[0]) * float(S[0, 0]), glass_cost=float(np_(o['cost'])[0]),
               sound_form=sf, thickness_index=tix, sound_in_level=bool(sound))
    if 'ri_ev' in o:
        rep['relative_illumination_ev'] = dict(field_07=float(np_(o['ri_ev'])[0, 0]), corner=float(np_(o['ri_ev'])[0, 1]),
                                               floor_corner=float(np_(o['ri_floor_ev'])[0, 1]), pupil_fraction_corner=float(np_(o['pupil_frac'])[0, 1]))
    if lens.notes: rep['notes'] = list(lens.notes)
    return rep


def draw(lens, path=None, ax=None, title=None, bar=BAR):
    """Section of the lens with rays at the axis, 0.7 field and corner (through the pupils the rules use). Saves to
    path when given; returns the matplotlib axes."""
    import matplotlib
    if path and ax is None: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    F, _ = _model(lens.N, bar); o = F.evaluate(np.asarray(lens.X, float)[None], np.asarray(lens.G)[None], np.array([int(lens.T)]), np.asarray(lens.S, float)[None], nray=64)
    pu = o['pupils'][0].detach().cpu().numpy(); p7, pc = float(pu[0]), float(pu[2])
    pupils = {0.0: [-1.0, 0.0, 1.0], 0.7: [-p7, 0.0, p7], 1.0: [-pc, 0.0, pc]}
    fig = None
    if ax is None: fig, ax = plt.subplots(figsize=(7.0, 3.2))
    f, fno = float(lens.S[0]), float(lens.S[1])
    DR.draw_section(ax, F, lens.X, lens.G, lens.T, lens.S, pupils, title=title or f'{f:.0f} mm f/{fno:.1f}, {lens.N} elements ({lens.layout})')
    ax.set_xlabel('mm')
    if path and fig is not None: fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)
    return ax


def air_gaps(lens, bar=BAR, margin=None, clear=1.02):
    """Smallest air gap (mm) between each pair of neighbouring surfaces that face each other across air, checked out to
    the mechanical edge: each surface is a sphere inside its clear aperture (the largest ray height of the rays the
    rules trace, at the axis, 0.7 field and corner, times `clear`) and flat beyond it, and an element's mechanical radius is its
    largest clear radius plus `margin` (default 1.0 mm below 15 mm, 1.5 mm above). The rules check air gaps on the
    axis only, so a negative value here (surfaces crossing near the rim) is a lens to fix before it is built.
    Returns a list of dicts: surfaces (1-based, front to back), gap on the axis, smallest gap, radius where it is."""
    F, _ = _model(lens.N, bar); o = F.evaluate(np.asarray(lens.X, float)[None], np.asarray(lens.G)[None], np.array([int(lens.T)]), np.asarray(lens.S, float)[None], nray=64)
    pu = o['pupils'][0].detach().cpu().numpy(); p7, pc = float(pu[0]), float(pu[2])
    curv, thick, n, stop, zep = DR.built(F, lens.X, lens.G, lens.T, lens.S); f, fno, hf = float(lens.S[0]), float(lens.S[1]), float(lens.S[2])
    H = np.zeros(len(curv))
    for frac, p in ((0.0, 1.0), (0.7, p7), (1.0, pc)):
        _, h = DR.trace_paths(curv, thick, n, zep, fno, hf, frac, np.linspace(-p, p, 21), f, -0.1 * thick.sum()); H = np.maximum(H, np.abs(h))
    H = H * clear
    z = np.concatenate([[0.0], np.cumsum(thick[:-1])]); S_ = len(curv)
    glass = [n[s, 0] > 1.0001 for s in range(S_)]                       # medium after surface s is glass
    elem_of = np.full(S_, -1); e = -1
    for s in range(S_):                                                 # surfaces bounding the same glass part share a mechanical radius
        if s == 0 or not glass[s - 1]: e += 1
        elem_of[s] = e
    hm = {}
    for s in range(S_):
        hm[elem_of[s]] = max(hm.get(elem_of[s], 0.0), H[s])
    mg = (lambda h: 1.0 if h < 15 else 1.5) if margin is None else (lambda h: float(margin))
    hm = {k: v + mg(v) for k, v in hm.items()}
    def zs(s, r):
        rr = min(r, H[s]); c = curv[s]
        return z[s] + (0.0 if c == 0 else c * rr * rr / (1 + np.sqrt(max(1 - (c * rr) ** 2, 0.0))))
    pairs = [(s, s + 1) for s in range(S_ - 1) if not glass[s] and stop not in (s, s + 1)]
    if 0 < stop < S_ - 1: pairs.append((stop - 1, stop + 1))            # across the stop: the iris sits in this gap
    out = []
    for a, b in sorted(pairs):
        if H[a] == 0 or H[b] == 0: continue
        rmax = min(hm[elem_of[a]], hm[elem_of[b]]); rr = np.linspace(0.0, rmax, 200)
        g = np.array([zs(b, r) - zs(a, r) for r in rr]); i = int(g.argmin())
        out.append(dict(surfaces=(a + 1, b + 1), axis_gap_mm=float(g[0]), min_gap_mm=float(g[i]), at_radius_mm=float(rr[i])))
    return out


def load_network(path, device=None):
    """(network, normalisation, quality normalisation) from a trained checkpoint: the lookjob17 network
    (lens.seqgen15.Denoiser15: network 19, seqgen19_104M.pt, or lookjob17, seqgen17_102M.pt) or an older lens.seqgen.TokenDenoiser."""
    import torch
    from lens import seqgen as SG
    d = torch.load(path, map_location=device or TG.DEV, weights_only=True)
    if 'bars' in d: return PIPE.load(path, device=device)
    net = SG.TokenDenoiser(**d['cfg']).float(); net.load_state_dict(d['ema']); net.eval()
    nz = lambda k: d[k].detach().cpu().numpy()
    return net, SG.Norm(d=dict(mu=nz('mu'), sd=nz('sd'))), SG.QNorm(d=dict(mu=nz('qmu'), sd=nz('qsd')))


def layouts(N):
    """All layouts of the N-element model, by name."""
    return list(models.get(N).NAMES)


def design(focal_length, f_number, elements, layout=None, n=64, network=None, polish_iters=30, bar=None, seed=0, steps=50, back_focus_min=None,
           finisher='polish'):
    """Candidate lenses for a spec, best first, each with its check() report. Starts: proposals of a trained network
    (network = path to a checkpoint, or the tuple load_network returns) or, without one, random valid designs.
    With network 19 (seqgen19_104M.pt) or the lookjob17 network (seqgen17_102M.pt) the starts go through
    lens.pipeline, by the procedure of that network's test (pipeline.PROCEDURES): network 19 pre-optimises (the
    real-ray blur stage up to 36.5 mm), polishes under lj19befadi only the starts that do not pass yet, and checks under
    lj19bfadi with the sound-form check; lookjob17 screens at 256 rays, polishes under lj17fa and checks under lj17fadi.
    bar: the verdict bar (default: the network's). With an older network or none, every start is polished
    (Levenberg-Marquardt, layout and glasses fixed) and checked with 1,024 rays under BAR. layout: a name from
    layouts(elements) or None (layouts drawn at random; network 19: buildable layouts only). finisher='hammer' (network
    19, needs a C compiler): the contrast hammer instead of the polish (lens.pipeline.finish)."""
    import torch
    from lens import seqgen as SG
    if back_focus_min is None: back_focus_min = float(models.get(4).BF_MIN_MM)
    if network is not None:
        net = load_network(network) if isinstance(network, str) else network
        if net[0].__class__.__name__ == 'Denoiser15':
            proc = PIPE.procedure_of(net); P = PIPE.PROCEDURES[proc]
            res = PIPE.design(net, focal_length, f_number, elements, layout=layout, n=n, seed=seed, steps=steps, back_focus_min=back_focus_min, keep_all=True,
                              finisher=finisher)
            out = [(r['lens'], check(r['lens'], bar=bar or P['bar'], sound=P['sound_in_good'])) for r in res]
            rank = {'good': 3, 'look': 2, 'valid': 1, 'invalid': 0}
            out.sort(key=lambda z: (rank[z[1]['level']], z[1]['mtf_headroom']), reverse=True)
            return out
        network = net
    bar = bar or BAR; N = int(elements); F, C = _model(N, bar); rng = np.random.default_rng(seed)
    if layout is None: T = rng.integers(0, F.NT, n)
    else:
        names = list(F.NAMES)
        if layout not in names: raise ValueError(f'unknown layout {layout!r}; see layouts({N})')
        T = np.full(n, names.index(layout))
    f = float(focal_length); S = np.repeat(np.array([[f, float(f_number), float(PL.hf_of(f)), float(back_focus_min), 1e9]]), n, 0)
    Xr, Gr, _ = F.random_designs(rng, n, T)
    if network is not None:
        net, norm, qn = load_network(network) if isinstance(network, str) else network
        st = np.zeros((n, models.N_MAX + 1, TK.NF)); st[:, :N + 1] = TK.to_tokens(Xr, Gr, T, N); X = np.zeros_like(Xr); G = np.zeros_like(Gr); h = n // 2
        for sl, gd in ((slice(0, h), 1.0), (slice(h, n), 2.0)):
            if sl.stop <= sl.start: continue
            q, qm = SG.ask(sl.stop - sl.start, qn, SG.QGOOD)
            with torch.no_grad():
                out = SG.sample(net, norm, st[sl], S[sl], q, qm, steps=steps, guidance=gd, seed=seed + sl.start)
            (Xs, Gs, Ts, ix), = TK.from_tokens(out).values(); o_ = np.argsort(ix); X[sl], G[sl], T[sl] = Xs[o_], Gs[o_], Ts[o_]
    else:
        X, G = Xr, Gr
    if polish_iters:
        X, _ = C.polish(X, G, T, S, polish_iters, C.FLOOR_STRICT, push=C.PUSH)
    out = []
    for i in range(n):
        lz = Lens(N, np.asarray(X[i]), np.asarray(G[i]), int(T[i]), S[i], name=f'candidate {i + 1}'); out.append((lz, check(lz, bar=bar)))
    rank = {'good': 3, 'look': 2, 'valid': 1, 'invalid': 0}
    out.sort(key=lambda z: (rank[z[1]['level']], z[1]['mtf_headroom']), reverse=True)
    return out
