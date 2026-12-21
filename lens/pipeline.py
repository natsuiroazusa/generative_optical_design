"""From a spec to checked lenses with the trained network (lens.seqgen15, the lookjob17 network), by the procedure its
held-out test used:

    sample  the network proposes radii, thicknesses, spaces and glasses for a layout, asked for a good lens with
            every aberration number 0 from 6 elements up (seqgen15.default_want; 4-5 elements: the plain good ask)
    preopt  third-order and few-ray pre-optimisation (lens.preopt), with the pull towards real thickness ratios
    screen  256 rays per field: starts whose chance of ending good is below CUT are dropped
    polish  30 Levenberg-Marquardt steps under the design bar (lens.criteria)
    check   1,024 rays per field under the verdict bar

    from lens import pipeline
    net = pipeline.load('seqgen17_102M.pt')
    res = pipeline.design(net, 50, 2.0, 8, n=64)          # list of dicts, best first
    res[0]['lens'], res[0]['level'], res[0]['headroom']

Bars: DESIGN_BAR (lj17fa) for the pre-optimisation and polish, BAR (lj17fadi) for the verdict, as in the test of
2026-12-21. A lens's headroom is its lowest MTF figure divided by its floor (per field, the 0.9 field and 20 lp/mm
included): 1 or more is good. The polish dominates the time: about a second per lens on a CPU, far less in batches
on a GPU."""
import os
os.environ.setdefault('LENS_GLASS', 'lj11')
import numpy as np
from lens import models, tokens as TK, preopt as PO, seqgen as SG, specs as PL

BAR = 'lj17fadi'          # verdict
DESIGN_BAR = 'lj17fa'     # pre-optimisation and polish
CUT = 0.33                # screen: keep starts whose chance of ending good is at least this
POLISH_ITERS = 30
PREOPT = dict(rays=True, tix=dict(start=0.25, el_start=0.9, scale=0.25, w=4.0))
TIX_MAX = 0.60            # sound form: thickness index at most this (95th percentile of real lenses)
# chance of a pre-optimised start ending good after the polish, by validity and 256-ray headroom (measured, lookjob14)
_EDGES = np.array([0.1, 0.2, 0.35, 0.5, 0.7, 1.0]); _PGOOD = np.array([0.01, 0.03, 0.04, 0.10, 0.33, 0.45, 0.69]); _P_INVALID = 0.008


def good_ask(N, qn=None):
    """The default ask for an N-element layout as a dict (lens.seqgen15.default_want): the good ask (seqgen.QGOOD)
    plus every aberration number 0 from 6 elements up. Pass it, changed, as `want` to ask for something else."""
    from lens import seqgen15 as SQ, tokens as TK
    st = np.zeros((1, int(N), TK.NF)); st[0, :, TK.K['kind']] = TK.ELEM
    return {k: (float(v[0]) if np.ndim(v) else v) for k, v in SQ.default_want(st, qn).items() if np.isfinite(v[0] if np.ndim(v) else v)}


def _np(t): return t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)


def chance(valid, headroom):
    """Chance that a pre-optimised start ends good after the polish (table measured on lookjob14's starts)."""
    return np.where(valid, _PGOOD[np.digitize(np.nan_to_num(headroom), _EDGES)], _P_INVALID)


def model(N, bar):
    F = models.get(N); C = models.criteria(N); F.set_bar(bar); return F, C


def labels(N, X, G, T, S, nray, bar=BAR, chunk=8192):
    """valid, look, good, headroom, thickness index and quality numbers of designs under `bar`, input order."""
    X, G, T, S = np.asarray(X, float), np.asarray(G, int), np.asarray(T, int), np.asarray(S, float); n = len(T)
    F, C = model(N, bar)
    out = dict(valid=np.zeros(n, bool), look=np.zeros(n, bool), good=np.zeros(n, bool), headroom=np.full(n, np.nan), tix=np.full(n, np.nan))
    order = np.argsort(T, kind='stable')
    for i in range(0, n, chunk):
        ix = order[i:i + chunk]; o = F.evaluate(X[ix], G[ix], T[ix], S[ix], nray=nray); v = _np(o['valid'])
        ag = _np(C._parts(o, C.FLOOR_STRICT, None, None, None)[1]); al = _np(C._parts(o, C.FLOOR_LOOK, None, None, None)[1])
        out['valid'][ix] = v; out['good'][ix] = ag & v; out['look'][ix] = (al | ag) & v
        out['headroom'][ix] = headroom(F, C, o)
        if 'tix' in o: out['tix'][ix] = _np(o['tix'])
    return out


def headroom(F, C, o):
    """Lowest MTF figure / its good floor, per lens: the six fields, per-lens floors where the bar has cells (fast
    wide limits), the 0.9 field and 20 lp/mm where the bar checks them."""
    ms = _np(F.mtf_score(o))
    hr = ms / (_np(F.mtf_floors(o, C.FLOOR_STRICT)) if F.BAR.get('cells') else _np(C.FLOOR_STRICT))
    if F.BAR.get('field9'): hr = np.concatenate([hr, _np(F.mtf9_score(o)) / _np(F.mtf9_floors(o, C.FLOOR_STRICT))], 1)
    if F.BAR.get('mtf20'): hr = np.concatenate([hr, _np(F.mtf20_values(o)) / F.BAR['mtf20']['strict']], 1)
    return np.nan_to_num(hr, nan=0.0).min(1)


def load(path, device=None):
    """(network, normalisation, quality normalisation) of a lens.seqgen15 checkpoint (tensors only)."""
    from lens import seqgen15 as SQ
    net, norm, qn, _ = SQ.load_net(path, device=device)
    return net, norm, qn


def spec(focal_length, f_number, half_field_deg=None, back_focus_min=None, back_focus_max=None):
    """A spec row (f mm, f-number, half field deg, back focus min mm, back focus max mm). Defaults: full frame, back
    focus from models.BF_MIN_MM (20 mm) up."""
    f = float(focal_length)
    hf = float(PL.hf_of(f)) if half_field_deg is None else float(half_field_deg)
    lo = float(models.get(4).BF_MIN_MM) if back_focus_min is None else float(back_focus_min)
    return np.array([f, float(f_number), hf, lo, 1e9 if back_focus_max is None else float(back_focus_max)])


def layout_ids(N, layout=None, n=1, rng=None):
    """Layout ids: the named layout (e.g. 'A B | C DE'), else drawn at random (end-stop layouts at the bar's weight)."""
    F = models.get(N)
    if layout is not None:
        names = list(F.NAMES)
        if layout not in names: raise ValueError(f'unknown layout {layout!r} for {N} elements; see lens.api.layouts({N})')
        return np.full(n, names.index(layout))
    w = np.ones(F.NT); w[F.end_stop(np.arange(F.NT))] = F.BAR.get('end_stop', {}).get('sample_weight', 1.0); w /= w.sum()
    return (rng or np.random.default_rng()).choice(F.NT, n, p=w)


def sample(net, N, T, S, seed=0, steps=50, want=None, batch=4096):
    """Raw network proposals for layouts T and spec rows S: (X, G) of the N-element model, input order. want: quality
    numbers to ask for (default: seqgen15.default_want, see good_ask)."""
    import torch
    from lens import seqgen15 as SQ
    model_, norm, qn = net; F = models.get(N); T = np.asarray(T); S = np.asarray(S, float)
    Xr, Gr, _ = F.random_designs(np.random.default_rng(seed), len(T), T); st = TK.to_tokens(Xr, Gr, T, N)
    out = []
    for i in range(0, len(T), batch):
        with torch.no_grad():
            tok, _ = SQ.sample(model_, norm, qn, st[i:i + batch], S[i:i + batch], want=want, steps=steps, seed=seed + i)
        out.append(tok)
    (X, G, _, ix), = TK.from_tokens(np.concatenate(out)).values(); o = np.argsort(ix)
    return X[o], G[o]


def finish(N, X, G, T, S, cut=CUT, iters=POLISH_ITERS, bar=BAR, design_bar=DESIGN_BAR):
    """Pre-optimise, screen, polish and check starts. Returns (X after the polish or the pre-opt, labels under `bar`
    at 1,024 rays, polished mask)."""
    T = np.asarray(T); S = np.asarray(S, float); G = np.asarray(G)
    model(N, design_bar); XP = PO.preopt(N, X, G, T, S, PREOPT)[0]
    L0 = labels(N, XP, G, T, S, 256, design_bar); p = chance(L0['valid'], L0['headroom']); m = np.flatnonzero(p >= cut)
    X1 = np.array(XP, float); pol = np.zeros(len(T), bool)
    if len(m):
        _, C = model(N, design_bar); Xm, _ = C.polish(XP[m], G[m], T[m], S[m], iters, C.FLOOR_STRICT, push=C.PUSH)
        X1[m] = _np(Xm); pol[m] = True
    return X1, labels(N, X1, G, T, S, 1024, bar), pol


def design(net, focal_length, f_number, elements, layout=None, n=64, seed=0, half_field_deg=None, back_focus_min=None,
           back_focus_max=None, cut=CUT, steps=50, want=None, keep_all=False):
    """Lenses for a spec, best first: dicts with the lens (lens.api.Lens), level, headroom, thickness index, sound
    form and whether it was polished. Only good and look-level lenses unless keep_all."""
    from lens import api
    N = int(elements); rng = np.random.default_rng(seed); T = layout_ids(N, layout, n, rng)
    S = np.repeat(spec(focal_length, f_number, half_field_deg, back_focus_min, back_focus_max)[None], n, 0)
    X, G = sample(net, N, T, S, seed=seed, steps=steps, want=want)
    X1, L, pol = finish(N, X, G, T, S, cut=cut)
    lev = np.where(L['good'], 'good', np.where(L['look'], 'look', np.where(L['valid'], 'valid', 'invalid')))
    res = []
    for i in range(n):
        if not keep_all and lev[i] not in ('good', 'look'): continue
        lz = api.Lens(N, X1[i], G[i], int(T[i]), S[i], name=f'{focal_length:g} mm f/{f_number:g}, {N} elements, start {i + 1}')
        res.append(dict(lens=lz, level=str(lev[i]), headroom=float(L['headroom'][i]), tix=float(L['tix'][i]),
                        sound=bool(np.nan_to_num(L['tix'][i], nan=9.0) <= TIX_MAX), polished=bool(pol[i])))
    rank = {'good': 3, 'look': 2, 'valid': 1, 'invalid': 0}
    res.sort(key=lambda r: (rank[r['level']], r['headroom']), reverse=True)
    return res
