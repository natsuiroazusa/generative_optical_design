"""From a spec to checked lenses with a trained network (lens.seqgen15), by the procedure of that network's held-out
test. The procedure is picked from the checkpoint (procedure_of): network 19 (v0.12) or the lookjob17 network (v0.11).

    sample  the network proposes radii, thicknesses, spaces and glasses for a layout, asked for a good lens with
            every aberration number 0 from 6 elements up (seqgen15.default_want; 4-5 elements: the plain good ask)
    preopt  third-order and few-ray pre-optimisation (lens.preopt), with the pull towards real thickness ratios;
            network 19, 36.5 mm and wider: the real-ray blur stage instead (preopt.blur_first)
    screen  lookjob17 only: 256 rays per field, starts whose chance of ending good is below CUT are dropped
    polish  30 Levenberg-Marquardt steps under the design bar (lens.criteria); network 19: only starts that do not
            pass yet
    check   1,024 rays per field under the verdict bar; network 19 also needs a sound form (thickness index and
            thickest element, see labels)

    from lens import pipeline
    net = pipeline.load('seqgen19_104M.pt')
    res = pipeline.design(net, 50, 2.0, 8, n=64)          # list of dicts, best first
    res[0]['lens'], res[0]['level'], res[0]['headroom']

Bars (PROCEDURES): network 19 lj19befadi for the pre-optimisation and polish, lj19bfadi for the verdict, as in its test of
2026-12-24; lookjob17 lj17fa / lj17fadi (2026-12-21). A lens's headroom is its lowest MTF figure divided by its floor
(per field, the 0.9 field and 20 lp/mm included): 1 or more is good. The polish dominates the time: a few seconds per
lens on a CPU, far less in batches on a GPU."""
import os
os.environ.setdefault('LENS_GLASS', 'lj11')
import numpy as np
from lens import models, tokens as TK, preopt as PO, seqgen as SG, specs as PL

BAR = 'lj17fadi'          # verdict (lookjob17 procedure; network 19: PROCEDURES['net19'])
DESIGN_BAR = 'lj17fa'     # pre-optimisation and polish
CUT = 0.33                # screen: keep starts whose chance of ending good is at least this
POLISH_ITERS = 30
PREOPT = dict(rays=True, tix=dict(start=0.25, el_start=0.9, scale=0.25, w=4.0))
TIX_MAX = 0.60            # sound form: thickness index at most this (95th percentile of real lenses)
THICK_CAP, WIDE_MM = 0.25, 47.6   # sound form: thickest element at most THICK_CAP x max(f, 47.6 mm)
BLUR_MAX_MM = 36.5        # network 19: the real-ray blur stage replaces the pre-optimisation up to this focal length
PROCEDURES = {
    'lookjob17': dict(bar='lj17fadi', design_bar='lj17fa', cut=CUT, blur_max_mm=0.0, polish_all=True, sound_in_good=False, buildable=False),
    'net19': dict(bar='lj19bfadi', design_bar='lj19befadi', cut=0.0, blur_max_mm=BLUR_MAX_MM, polish_all=False, sound_in_good=True, buildable=True),
}
# chance of a pre-optimised start ending good after the polish, by validity and 256-ray headroom (measured, lookjob14)
_EDGES = np.array([0.1, 0.2, 0.35, 0.5, 0.7, 1.0]); _PGOOD = np.array([0.01, 0.03, 0.04, 0.10, 0.33, 0.45, 0.69]); _P_INVALID = 0.008


def good_ask(N, qn=None):
    """The default ask for an N-element layout as a dict (lens.seqgen15.default_want): the good ask (seqgen.QGOOD)
    plus every aberration number 0 from 6 elements up. Pass it, changed, as `want` to ask for something else."""
    from lens import seqgen15 as SQ, tokens as TK
    st = np.zeros((1, int(N), TK.NF)); st[0, :, TK.K['kind']] = TK.ELEM
    return {k: (float(v[0]) if np.ndim(v) else v) for k, v in SQ.default_want(st, qn).items() if np.isfinite(v[0] if np.ndim(v) else v)}


def _np(t): return t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)


def procedure_of(net):
    """'net19' for a checkpoint that knows the colour and centre limits (network 19 and later), else 'lookjob17'."""
    qn = net[2]; return 'net19' if qn is not None and len(qn.mu) > SG.QI_ALL['col_sph'] else 'lookjob17'


def _efl_tok(tok):
    """Paraxial focal length (token units) of token rows (B, L, NF)."""
    tok = np.asarray(tok, float); B, L, _ = tok.shape; K = TK.K
    a, b, c, d = np.ones(B), np.zeros(B), np.zeros(B), np.ones(B); n_prev = np.ones(B); cem_prev = np.zeros(B, bool)
    for j in range(L):
        r = tok[:, j]; el = r[:, K['kind']] == TK.ELEM; st = r[:, K['kind']] == TK.STOP; n = np.where(el, r[:, K['nd']], 1.0)
        cem = el & (r[:, K['cem']] > 0.5)
        P = np.where(el, (n - np.where(cem_prev, n_prev, 1.0)) * r[:, K['c_front']], 0.0); c, d = c - P * a, d - P * b
        t = np.where(el, r[:, K['thick']] / n, 0.0); a, b = a + t * c, b + t * d
        P = np.where(el & ~cem, (1.0 - n) * r[:, K['c_back']], 0.0); c, d = c - P * a, d - P * b
        t = np.where((el & ~cem) | st, r[:, K['space']], 0.0); a, b = a + t * c, b + t * d
        n_prev = np.where(el, n, n_prev); cem_prev = np.where(el | st, cem, cem_prev)
    with np.errstate(divide='ignore'): return -1.0 / c


def thick_over(N, X, G, T, S):
    """Designs whose thickest element is above THICK_CAP x max(f, 47.6 mm)."""
    tok = TK.to_tokens(np.asarray(X, float), np.asarray(G, int), np.asarray(T, int), N); S = np.asarray(S, float).reshape(len(tok), -1)
    th = np.where(tok[..., TK.K['kind']] == TK.ELEM, tok[..., TK.K['thick']], 0.0).max(1) / np.abs(_efl_tok(tok))
    return np.nan_to_num(th * S[:, 0] / np.maximum(S[:, 0], WIDE_MM), nan=9.0) > THICK_CAP


def chance(valid, headroom):
    """Chance that a pre-optimised start ends good after the polish (table measured on lookjob14's starts)."""
    return np.where(valid, _PGOOD[np.digitize(np.nan_to_num(headroom), _EDGES)], _P_INVALID)


def model(N, bar):
    F = models.get(N); C = models.criteria(N); F.set_bar(bar); return F, C


def labels(N, X, G, T, S, nray, bar=BAR, chunk=8192):
    """valid, look, good, headroom, thickness index and sound form (thickness index <= TIX_MAX and thickest element
    under THICK_CAP) of designs under `bar`, input order."""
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
    out['sound'] = (np.nan_to_num(out['tix'], nan=9.0) <= TIX_MAX) & ~thick_over(N, X, G, T, S) if n else np.zeros(0, bool)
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


def layout_ids(N, layout=None, n=1, rng=None, buildable=False):
    """Layout ids: the named layout (e.g. 'A B | C DE'), else drawn at random (end-stop layouts at the bar's weight).
    buildable (network 19): only layouts that meet the cemented-group rule of lens.manuf (no group of 4 or more, at
    most one triplet), the layouts its bank and its test were made in."""
    F = models.get(N)
    if layout is not None:
        names = list(F.NAMES)
        if layout not in names: raise ValueError(f'unknown layout {layout!r} for {N} elements; see lens.api.layouts({N})')
        return np.full(n, names.index(layout))
    w = np.ones(F.NT); w[F.end_stop(np.arange(F.NT))] = F.BAR.get('end_stop', {}).get('sample_weight', 1.0)
    if buildable:
        from lens import manuf as MF
        w = w * MF.allowed(N)
    w /= w.sum()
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


def finish(N, X, G, T, S, cut=None, iters=POLISH_ITERS, bar=None, design_bar=None, procedure='lookjob17', finisher='polish',
           hammer_seconds=(5.0, 10.0), workers=None, return_glass=False):
    """Pre-optimise, screen, polish and check starts by `procedure` (PROCEDURES; cut / bar / design_bar override it).
    finisher='hammer' (network 19 only, needs a C compiler): the starts that do not pass after the pre-optimisation get
    the contrast hammer (lens.hammer, arm G) for hammer_seconds[0] s of CPU, and, if no lens it kept passes, another
    hammer_seconds[1] s with another seed, in place of the polish; `workers` hammers at once (default: CPU count).
    Returns (X after the polish or the pre-opt, labels under the verdict bar at 1,024 rays, polished mask); with
    return_glass (X, G, labels, mask): the hammer's glass swaps change G."""
    P = PROCEDURES[procedure]; cut = P['cut'] if cut is None else cut; bar = bar or P['bar']; design_bar = design_bar or P['design_bar']
    T = np.asarray(T); S = np.asarray(S, float); G = np.array(G); XP = np.array(X, float)
    model(N, design_bar); wide = S[:, 0] <= P['blur_max_mm']
    if wide.any(): XP[wide] = _np(PO.blur_first(N, XP[wide], G[wide], T[wide], S[wide])[0])
    if (~wide).any(): XP[~wide] = _np(PO.preopt(N, XP[~wide], G[~wide], T[~wide], S[~wide], PREOPT)[0])
    if P['polish_all']: todo = np.ones(len(T), bool)
    else:
        L0 = labels(N, XP, G, T, S, 1024, bar); todo = ~(L0['good'] & L0['sound'] if P['sound_in_good'] else L0['good'])
    if cut > 0:
        L1 = labels(N, XP, G, T, S, 256, design_bar); todo &= chance(L1['valid'], L1['headroom']) >= cut
    m = np.flatnonzero(todo); X1 = np.array(XP, float); pol = np.zeros(len(T), bool)
    if len(m) and finisher == 'hammer':
        if procedure != 'net19': raise ValueError("finisher='hammer' judges by network 19's verdict: use it with procedure 'net19'")
        X1[m], G[m] = _hammer_all(N, XP[m], G[m], T[m], S[m], hammer_seconds, workers); pol[m] = True
    elif len(m):
        _, C = model(N, design_bar); Xm, _ = C.polish(XP[m], G[m], T[m], S[m], iters, C.FLOOR_STRICT, push=C.PUSH)
        X1[m] = _np(Xm); pol[m] = True
    L = labels(N, X1, G, T, S, 1024, bar)
    if P['sound_in_good']: L['good'] = L['good'] & L['sound']; L['look'] = L['look'] & L['sound']
    return (X1, G, L, pol) if return_glass else (X1, L, pol)


def _hammer_all(N, X, G, T, S, seconds, workers=None):
    """The contrast hammer on each start (lens.hammer.run, arm G, judged by network 19's verdict); (X, G) of the lenses
    it returns (the start itself when no lens it kept passes)."""
    from concurrent.futures import ThreadPoolExecutor
    from lens import api, hammer as H
    ps = [api.to_prescription(api.Lens(N, X[i], G[i], int(T[i]), S[i])) for i in range(len(T))]     # torch work here, one at a time
    def one(i):
        out = np.asarray(X[i], float), np.asarray(G[i])
        for k, sec in enumerate(seconds):
            try: zh, info = H.run(ps[i], seconds=sec, seed=1 + k, arm='G')
            except (ValueError, RuntimeError, KeyError): break
            if info['passes'] and info['taken'] != 'start':
                if int(zh.T) == int(T[i]): out = np.asarray(zh.X, float), np.asarray(zh.G)
                break
        return out
    with ThreadPoolExecutor(workers or os.cpu_count() or 1) as ex: r = list(ex.map(one, range(len(T))))
    return np.stack([a for a, _ in r]), np.stack([b for _, b in r])


def design(net, focal_length, f_number, elements, layout=None, n=64, seed=0, half_field_deg=None, back_focus_min=None,
           back_focus_max=None, cut=None, steps=50, want=None, keep_all=False, procedure=None, finisher='polish'):
    """Lenses for a spec, best first: dicts with the lens (lens.api.Lens), level, headroom, thickness index, sound
    form and whether it was polished. Only good and look-level lenses unless keep_all."""
    from lens import api
    N = int(elements); rng = np.random.default_rng(seed); procedure = procedure or procedure_of(net)
    T = layout_ids(N, layout, n, rng, PROCEDURES[procedure]['buildable'])
    S = np.repeat(spec(focal_length, f_number, half_field_deg, back_focus_min, back_focus_max)[None], n, 0)
    X, G = sample(net, N, T, S, seed=seed, steps=steps, want=want)
    X1, G, L, pol = finish(N, X, G, T, S, cut=cut, procedure=procedure, finisher=finisher, return_glass=True)
    lev = np.where(L['good'], 'good', np.where(L['look'], 'look', np.where(L['valid'], 'valid', 'invalid')))
    res = []
    for i in range(n):
        if not keep_all and lev[i] not in ('good', 'look'): continue
        lz = api.Lens(N, X1[i], G[i], int(T[i]), S[i], name=f'{focal_length:g} mm f/{f_number:g}, {N} elements, start {i + 1}')
        res.append(dict(lens=lz, level=str(lev[i]), headroom=float(L['headroom'][i]), tix=float(L['tix'][i]),
                        sound=bool(L['sound'][i]), polished=bool(pol[i])))
    rank = {'good': 3, 'look': 2, 'valid': 1, 'invalid': 0}
    res.sort(key=lambda r: (rank[r['level']], r['headroom']), reverse=True)
    return res
