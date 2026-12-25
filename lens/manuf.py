"""Manufacturability rules of round B (bars lj18*; owner 2026-12-21: 'the model tends to use multi-element cemented groups
frequently, maybe it's time to introduce manufacturability').

The rules, with the numbers behind them (1,629 good tune17 gate designs against 238 real lenses):
  groups   a cemented group has at most `group_max` (3) elements and a lens at most `triplets_max` (1) group of three.
           Ours: 23% have a group of 4-5; real: none, and 3% have a triplet. A property of the layout alone, so it is a
           mask over the layout list (allowed()): layout ids and the list itself (model.TOPOS) stay as they are, because
           stored lenses refer to them.
  signs    a cemented group holds at least one positive and one negative element: a cemented pair joins opposite signs, a
           triplet may be + + - (the old Sonnar types; 4 of the 9 real triplets) but not + + +. Real: one cemented group of
           256 breaks it. It enters the bar's 'every element does work' margin: in a group of one sign the weakest element's
           power counts as negative (signed_power()), so the margin rises steadily while a polish moves that element through
           zero power to the other sign. With |power| instead, the 0.15 floor on both sides of zero is a wall between them.
  rim gap  two glass surfaces facing each other across air never cross, out to the mechanical edge. Each surface is curved
           out to `carry` (1.02) x its own clear aperture and flat from there to the edge of its element, `land` mm further
           out; the gap is taken up to the smaller of the two elements' edges (no glass faces glass beyond it), and also
           across the stop. Earlier bars checked the vertex and the clear aperture itself, with nothing beyond, and the
           polish parks designs exactly there: lookjob16's gate picks L07 and L09 have 0.014-0.018 mm at the clear
           aperture and cross by 0.29 / 0.17 mm 2% further out (the mounting margin of the mechanical starter pack, where
           they were found to be unbuildable). At 1.02 the rule fails 9% of the good lookjob17 and 11% of the good
           tune17 gate designs; at 1.00 it fails none. (Clear apertures of 2026-12-21. With lj18b's, which hold every rim ray
           of beams aimed at the real stop: 10%, 14%, and 6 of the 94 real lenses that meet the bar's other build rules.)
           Polish cost (never a rule) below `gap_soft` mm.

Everything takes plain tensors, so the real-ray bar (model._eval_topo), the third-order pre-optimiser (preopt) and the
bank re-judge share one definition. Surface shapes come in through a callable sag(s, r) = sag of surface s at height r (B,)
in f units; pass aspheric=True when a surface may be non-spherical, and the gap is then sampled at more radii (between two
spheres it changes monotonically between the radii used here, so the three of them are exact)."""
import functools, numpy as np, torch

MFG18 = dict(group_max=3, triplets_max=1, land=1.0, carry=1.02, gap_soft=0.1, gap_w=0.5, pair_soft=0.30, pair_w=0.5)
FAR = 1e3                                                     # filler for 'no such gap / pair' in fixed-width outputs


# ------------------------------------------------------------------------------------------------ layouts
def group_sizes(cem):
    """Sizes of the element groups front to back (1 = single element) from the cement flags between neighbours."""
    out = [1]
    for c in cem:
        if c: out[-1] += 1
        else: out.append(1)
    return out


def layout_ok(cem, rules=MFG18):
    g = group_sizes(cem); return max(g) <= rules['group_max'] and sum(x >= 3 for x in g) <= rules['triplets_max']


def n_groups(cem):
    """Cemented groups (two or more elements) of a layout."""
    return sum(x >= 2 for x in group_sizes(cem))


@functools.lru_cache(maxsize=None)
def _tables(N, group_max, triplets_max):
    from lens import models
    M = models.get(N); r = dict(group_max=group_max, triplets_max=triplets_max); c = {}
    for cem, _ in M.TOPOS:
        if cem not in c: c[cem] = (layout_ok(cem, r), n_groups(cem))
    return np.array([c[cem][0] for cem, _ in M.TOPOS], bool), np.array([c[cem][1] for cem, _ in M.TOPOS], np.int8)


def allowed(N, rules=MFG18):
    """(NT,) bool: the layouts of the N-element model that meet the group rule."""
    return _tables(int(N), rules['group_max'], rules['triplets_max'])[0]


def groups_of(N, rules=MFG18):
    """(NT,) cemented groups per layout of the N-element model."""
    return _tables(int(N), rules['group_max'], rules['triplets_max'])[1]


# ------------------------------------------------------------------------------------------------ power signs in cemented groups
def _groups(ph, cem):
    """Per element group of every row: (ids (B, N) of the elements' groups, strongest positive power, strongest negative
    |power|, weakest |power|, each (B, N) by group id, 0 / 0 / FAR where there is no such group). cem: flags of one layout, or
    a bool tensor (B, N - 1) with a layout per row."""
    c = cem if isinstance(cem, torch.Tensor) else torch.tensor([bool(x) for x in cem], dtype=torch.bool)[None].expand(len(ph), -1); i = torch.cat([torch.zeros(len(ph), 1, dtype=torch.long), torch.cumsum((~c).long(), 1)], 1); z = torch.zeros_like(ph)
    return i, z.scatter_reduce(1, i, torch.clamp(ph, min=0), 'amax'), z.scatter_reduce(1, i, torch.clamp(-ph, min=0), 'amax'), torch.full_like(ph, FAR).scatter_reduce(1, i, ph.abs(), 'amin')


def signed_power(ph, cem):
    """|power| of every element, (B, N) in element order; negative for the weakest element of a cemented group whose
    elements all have the same sign."""
    a = ph.abs(); i, pos, neg, weak = _groups(ph, cem); one = torch.minimum(pos, neg) <= 0; n = torch.zeros_like(ph).scatter_add(1, i, torch.ones_like(ph))
    return torch.where(one.gather(1, i) & (n.gather(1, i) > 1) & (a == weak.gather(1, i)), -a, a)


def pair_power(ph, cem):
    """(B, N - 1), one value per cemented group (front to back, then FAR): how far the group is from having one sign only. Its
    strongest positive or strongest negative element, whichever is weaker (a pair: the weaker element); minus the weakest
    element's |power| when all have the same sign."""
    i, pos, neg, weak = _groups(ph, cem); n = torch.zeros_like(ph).scatter_add(1, i, torch.ones_like(ph)); m = torch.minimum(pos, neg); v = torch.where(n > 1, torch.where(m > 0, m, -weak), torch.full_like(ph, FAR))
    return v[:, :max(ph.shape[1] - 1, 1)]                     # N groups means none is cemented: nothing is lost


def mix_signs(X, phi, nd, cem):
    """Random starts whose cemented groups hold both power signs. X (n, 4N + 1) drawn element by element, phi (n, N) the drawn
    powers, nd (n, N), cem (n, N - 1) cement flags. Where a group drew one sign only, its weakest element is mirrored (|phi|
    kept). The back curvatures follow from the joint in front, so every element gets the power it was given (the joint used
    to replace the front curvature alone, which changed power and sign)."""
    X = np.array(X, float); phi = np.array(phi, float); cem = np.asarray(cem) > 0; flip = np.where((signed_power(torch.as_tensor(phi), torch.as_tensor(cem)) < 0).cpu().numpy(), -1.0, 1.0)
    phi *= flip; X[:, :2 * phi.shape[1]] *= np.repeat(flip, 2, 1)                        # both curvatures: the mirrored element, same bending
    for e in range(cem.shape[1]):
        i = np.flatnonzero(cem[:, e]); joint = X[i, 2 * e + 1]; X[i, 2 * e + 2] = joint; X[i, 2 * e + 3] = joint - phi[i, e + 1] / (nd[i, e + 1] - 1)
    return X


# ------------------------------------------------------------------------------------------------ rim gaps
def air_gaps(sag, tk, H, el, fmm, rules=MFG18, aspheric=False, samples=13):
    """(B, N - 1) narrowest axial gap in mm between element e and e + 1 anywhere from the axis to the mechanical edge
    (module docstring); FAR where they are cemented.
    sag(s, r) sag of surface s at height r, tk (B, S) spacings, H (B, S) clear semi-apertures (all f units), el the front
    surface index of every element (its back surface is the next one), fmm (B,) focal length in mm."""
    B = tk.shape[0]; H = H * rules['carry']; out = torch.full((B, max(len(el) - 1, 1)), FAR); rim = [torch.maximum(H[:, s], H[:, s + 1]) + rules['land'] / fmm for s in el]
    for e in range(len(el) - 1):
        a, b = el[e] + 1, el[e + 1]                           # back surface of element e, front surface of element e + 1
        if a == b: continue                                   # cemented: one shared surface
        d = tk[:, a:b].sum(1); ha, hb = H[:, a], H[:, b]; rmax = torch.minimum(rim[e], rim[e + 1])
        r = [torch.zeros(B), torch.minimum(torch.minimum(ha, hb), rmax), torch.minimum(torch.maximum(ha, hb), rmax)]
        if aspheric: r += [rmax * k / samples for k in range(1, samples)]
        g = torch.stack([d + sag(b, torch.minimum(x, hb)) - sag(a, torch.minimum(x, ha)) for x in r], 1)
        out[:, e] = g.min(1).values * fmm
    return out


def soft(o, rules):
    """Polish residuals (B, 2N - 2) from an evaluate() output: air gaps under gap_soft, cemented groups that nearly have one
    sign only (pair_power). Never part of acceptance."""
    g = torch.clamp(rules['gap_soft'] - o['mf_gap'], min=0) / rules['gap_soft'] * rules['gap_w']
    p = torch.clamp(rules['pair_soft'] - o['mf_pair'], min=0) / rules['pair_soft'] * rules['pair_w']
    return torch.nan_to_num(torch.cat([g, p], 1), nan=1.0, posinf=1.0)


# ------------------------------------------------------------------------------------------------ token rows
FAIL_GROUP, FAIL_PAIR, FAIL_GAP = 1, 2, 4


def check(tok, S, rules=MFG18, chunk=1_000, bar='lj18bf'):
    """The three hard rules for token rows of any element counts and layouts: dict of code (0 = meets them all, else FAIL_*
    bits), gap (narrowest air gap, mm) and pair (smallest pair_power of a cemented group, 1 / f), one value per row.
    Same numbers as evaluate() under `bar`, which only sets the beams the clear apertures are taken from (lj18b: aimed at the
    real stop, lj18: at the paraxial pupil). All rows of one element count and stop position are traced as one batch (evaluate
    makes one pass per layout, and a bank has thousands): every row gets the same 2N + 1 surfaces, both of every element and
    the stop; the second surface of a cemented joint has equal media on both sides and no thickness. Spherical lenses only:
    rows with aspheric terms (fields 10-13) are refused, evaluate() judges those."""
    from lens import tokens as TK, model as M, glass as TG
    from lens.rt import trace
    K = TK.K; tok = np.asarray(tok); S = np.asarray(S, float); n = len(tok)
    if tok.shape[-1] > 10 and np.any(tok[..., 10:]): raise ValueError('manuf.check: aspheric rows; use evaluate()')
    out = dict(code=np.zeros(n, np.uint8), gap=np.full(n, -9.0, np.float32), pair=np.full(n, FAR, np.float32)); ne = (tok[..., K['kind']] == TK.ELEM).sum(1); T_ = lambda a: TG.T(a, TG.DT); BR = M.BARS[bar]; stop = (tok[..., K['kind']] == TK.STOP).argmax(1)
    for N, p in np.unique(np.stack([ne, stop], 1), axis=0):
        rows = np.flatnonzero((ne == N) & (stop == p)); q = 2 * N + 1; st = 2 * p; fr = np.array([2 * e + (e >= p) for e in range(N)]); bk = fr + 1   # surfaces: the stop, front and back of every element
        for j in range(0, len(rows), chunk):
            i = rows[j:j + chunk]; t = tok[i].astype(float); B = len(i); kind = t[..., K['kind']]; at = np.nonzero(kind == TK.ELEM)[1].reshape(B, N); r = np.arange(B); el = t[r[:, None], at]
            cem = (el[:, :-1, K['cem']] > 0.5) & (at[:, 1:] - at[:, :-1] == 1); nd = el[..., K['nd']]; c, d, m = np.zeros((B, q)), np.zeros((B, q)), np.ones((B, q))
            c[:, fr], c[:, bk], d[:, fr], m[:, fr] = el[..., K['c_front']], el[..., K['c_back']], el[..., K['thick']], nd; d[:, bk] = el[..., K['space']]
            if p < N: d[:, st] = t[:, p, K['space']]
            for e in range(N - 1): k = cem[:, e]; c[k, fr[e + 1]] = c[k, bk[e]]; m[k, bk[e]] = nd[k, e + 1]; d[k, bk[e]] = 0.0      # cemented: the next glass starts at the joint
            c, d, m, sp = T_(c), T_(d), T_(m)[..., None], T_(S[i]); f, _ = M.efl_bfl(c, d, m); c = c * f[:, None]; d = d / f[:, None]; d = torch.cat([d[:, :-1], M.efl_bfl(c, d, m)[1][:, None]], 1)
            zep = M.entrance_pupil(c, d, m, st); H = []; aim = M.stop_aimer(c, d, m, st, zep, sp[:, 1], sp[:, 2], None, BR['aim'])[1] if BR.get('aim') else None
            def beam(fld, px, py):
                if aim: px, py = aim(fld, px, py)[:2]
                O, D = TG.launch(zep, sp[:, 1], sp[:, 2] * fld, px, py); H.append(trace(c, d, m, O, D, 0)[3])
            m7, s7, mc, sc = (v[:, None] for v in M.pupils_of(BR, sp[:, 0], sp[:, 1])); k9 = (0.9 - 0.7) / 0.3; beam(0.0, [0.0], [1.0])      # the rays model._eval_topo takes the clear apertures from, less those that cannot be the largest
            if BR.get('rim_h'):                                                                   # the whole rim of the off-axis beams (2026-12-22); left and right half are mirror images, so one half does
                th = np.linspace(0, 2 * np.pi, int(BR['rim_h']) + 1)[:-1]; th = th[np.cos(th) > -1e-9]
                for fld, (pm, ps) in ((0.7, (m7, s7)), (0.9, (m7 + k9 * (mc - m7), s7 + k9 * (sc - s7))), (1.0, (mc, sc))): beam(fld, ps * T_(np.cos(th))[None], pm * T_(np.sin(th))[None])
            else: z = 0 * m7; beam(0.7, torch.cat([z, z], 1), torch.cat([m7, -m7], 1)); beam(1.0, torch.cat([z, z, sc], 1), torch.cat([mc, -mc, z], 1))
            H = torch.stack(H).max(0).values * BR['hfac']; sag = lambda s, h: c[:, s] * h * h / (1 + torch.sqrt(torch.clamp(1 - (c[:, s] * h) ** 2, min=1e-12))); joined = torch.as_tensor(cem)
            nf = m[:, fr, 0]; ph = (nf - 1) * (c[:, fr] - c[:, bk]) + (nf - 1) ** 2 * d[:, fr] * c[:, fr] * c[:, bk] / nf
            g = torch.where(joined, FAR, air_gaps(sag, d, H, fr, sp[:, 0], rules)[:, :N - 1]); w = pair_power(ph, joined)
            g, w = np.nan_to_num(g.min(1).values.cpu().numpy(), nan=-9.0), w.min(1).values.cpu().numpy(); pat, inv = np.unique(cem, axis=0, return_inverse=True); ok = np.array([layout_ok(x, rules) for x in pat])[inv.reshape(-1)]
            out['gap'][i], out['pair'][i] = g, w; out['code'][i] = FAIL_GROUP * ~ok + FAIL_PAIR * ~(w > 0) + FAIL_GAP * (g < 0)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def describe(tok):
    """Cemented-group statistics of token rows (thin-lens powers): the numbers of the plan's table."""
    from lens import tokens as TK
    K = TK.K; el = joints = same = 0; ng, big, four = [], [], []
    for r in np.asarray(tok, float):
        r = r[r[:, K['kind']] == TK.ELEM]; cem = r[:-1, K['cem']] > 0.5; ph = (r[:, K['nd']] - 1) * (r[:, K['c_front']] - r[:, K['c_back']]); g = group_sizes(cem)
        el += len(r); joints += int(cem.sum()); same += int((cem & (ph[:-1] * ph[1:] > 0)).sum()); ng.append(sum(x >= 2 for x in g)); big.append(max(g) >= 3); four.append(max(g) >= 4)
    n = max(len(ng), 1)
    return dict(lenses=len(ng), elements_per_lens=el / n, groups_per_lens=float(np.sum(ng)) / n, with_3plus=float(np.sum(big)) / n, with_4plus=float(np.sum(four)) / n,
                same_sign_joints=same / max(joints, 1), groups_hist=np.bincount(np.array(ng, int), minlength=6).tolist())
