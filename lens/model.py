"""Free 6-element lens model (lookjob9; free5 with N = 6: same optics, rules and criteria).
Any 6 singlet elements in a row; each of the 5 spaces between them is air or cemented; the aperture stop sits in any air
space, in front, or behind: 144 layouts. Variables x (25, before scaling to f = 1; the build divides by the focal length):
  x[0..11]  curvatures: element e front = x[2e], back = x[2e+1]   (cemented: front of e+1 is the joint = back of e)
  x[12..17] centre thicknesses of elements 0..5
  x[18..22] air gaps between elements (0-1, ..., 4-5), used only where that space is air and holds no stop
  x[23], x[24] = sa, sb: last element -> stop and stop -> next element (front stop: only sb; rear stop: only sa)
Unused variables are set to canonical values (canon()). Glasses G (6): one per element. Spec: (f mm, f-number, half field).
Physical rules as lookjob6-8: back focus >= 15 mm (lookjob9: a spec with 5 columns (f, N, half field, low, high) holds
the back focus in [low, high] mm instead), first surface to image <= 2f, no element thicker than 0.3f, every
element's own power >= 0.15 of the system's. evaluate() (alias evaluate6) traces every layout with the same optics code.
Pass criteria ("bar", set_bar()): 'old' = lookjob6-8, exactly; 'cal' = calibrated on 16 commercial patent lenses
(Dec 2026): vignetting allowed (0.7 field pupil 0.75 tall; corner 0.45 tall x 0.8 wide; used for the MTF, the ray-pass
check and the lens diameters), ray heights x1.00, glass edge >= 0.5 mm, centre >= 0.8 mm, air may touch, length <= 2.5f,
thickest element <= 0.4f; core6 reads the colour and distortion limits from the same bar (no axial-colour limit)."""
import itertools, numpy as np, torch
from lens import glass as TG
from lens.rt import paraxial, efl_bfl, trace
DEV = TG.DEV; N = 6; NV = 4 * N + 1; NV6 = NV; NMARG = 22
CV, TH0, GAP0, SA, SB = 2 * N, 2 * N, 3 * N, 4 * N - 1, 4 * N   # curvatures 0..2N-1, thicknesses, gaps, stop distances
LET = 'ABCDEFGH'[:N]
# lookjob6 physical rules (added after lookjob5 let virtual images, slab-thick elements and idle elements through)
BF_MIN_MM = 15.0      # back focus: last lens surface to image, at least this (mm)
TRACK_MAX_F = 2.0     # first surface (stop included) to image, at most this many focal lengths
THICK_MAX_F = 0.3     # no element thicker (centre) than this many focal lengths
POWER_MIN = 0.15      # every element's own power in air at least this fraction of the system power
# pass criteria. pupil7 / corner = (meridional, sagittal) pupil scale at 0.7 field / full field; hfac = ray-height factor
# for lens diameters; lim = mm limits; dist = |distortion| limit (fraction); lat = lateral colour (um, full-frame
# equivalent); ax = paraxial axial colour (DOF units) or None for no limit. Keys of dist/lat/ax: 'strict' (good), 'look'.
# mpush = how far inside every margin the polish aims (mm for lens limits; acceptance stays at margin >= 0).
# mtf_w = weights of the MTF at (10, 20, 30, 40) lp/mm full-frame equivalent; the weighted sum per field and azimuth
# is what the MTF floors check ('old': 20 lp/mm alone; 'cal': 30% 10 + 50% 20 + 20% 40 lp/mm).
BARS = {'old': dict(pupil7=(1.0, 1.0), corner=(0.5, 1.0), hfac=1.05, lim=dict(glass_centre=1.0, glass_edge=0.8, air=0.1),
                    track_max_f=TRACK_MAX_F, thick_max_f=THICK_MAX_F, dist=dict(strict=0.01, look=0.01),
                    lat=dict(strict=6.0, look=12.0), ax=dict(strict=1.0, look=2.0), mpush=0.0, mtf_w=(0.0, 1.0, 0.0, 0.0)),
        'cal': dict(pupil7=(0.75, 1.0), corner=(0.45, 0.8), hfac=1.0, lim=dict(glass_centre=0.8, glass_edge=0.5, air=0.0),
                    track_max_f=2.5, thick_max_f=0.4, dist=dict(strict=0.015, look=0.025),
                    lat=dict(strict=10.0, look=20.0), ax=None, mpush=0.02, mtf_w=(0.3, 0.5, 0.0, 0.2))}
# lookjob9: the calibrated criteria, MTF from 128 pupil rays per wavelength in the polish (64 let the polish tune designs to
# the estimator's noise; every pass is re-checked with 1024 rays, core6.verify), and a soft penalty (polish only, not a
# rule) on any element thicker than 0.15f.
BARS['lj9'] = dict(BARS['cal'], nray=128, thick_soft=0.15, thick_w=1.0)
# lookjob10: + element rules at the mechanical diameter (clear aperture + land mm): steepest surface h/R <= steep, edge >= edge mm,
# diameter / thinnest point (centre or edge) <= dt. Calibrated on the author's verdicts on 18 lookjob9 lenses (all 18 reproduced; see verdicts in refine10.VERDICTS).
# track_soft: the polish also carries a soft cost on overall length beyond (back-focus floor + track_soft) focal lengths (never a rule).
BARS['lj10'] = dict(BARS['lj9'], manuf=dict(steep=0.72, edge=0.5, dt=40.0, land=1.0), track_soft=0.9, track_w=1.0)
# lookjob11 (Dec 2026), from what lookjob10 and the patent comparison showed:
# - wl_w: weights of the d, F, C lines in the MTF (and in its best focus): d counts double, so a lens cannot pass with the
#   brightest part of the spectrum out of focus (the 135 mm f/1.4 of lookjob10 did);
# - ax_um: axial colour as the blur diameter it causes at full aperture (focus spread of d, F, C / f-number, um), good / look;
#   seven 1978-1984 six-element Gauss patents at f/1.8-2.5 measure 21-81 um (US4234242A 81 um);
# - ax: the old depth-of-focus axial-colour limit stays off;
# - steepness hard limit, element rules, distortion: as lj10 (the author judged f18-f's problem to be its steep element, so 0.72 stays).
# Glass: anomalous-dispersion glasses are allowed again under lj11 (priced in); set LENS_GLASS=lj11 before import (lens.glass).
# - steep_soft (author, Dec 2026, after f18-f: 'it is the element, especially the third one'): a slight cost on the steepness of
#   the inner elements (all but the first and last), from `start` up to the hard limit, where it reaches `w`. The hard 0.72
#   still applies to every element. Judged lenses: all 8 sound ones have inner steepness <= 0.68; 6 of the 10 unsound ones > 0.60.
# - iris (author, Dec 2026): the lens is also checked stopped down to f/16. The blades then cover the stop plane from the
#   f/16 opening out to the full one, so no glass may cross the stop plane there (gap >= `gap` mm on both sides). Earlier
#   bars checked the gap only at the full opening, so a convex surface could poke through the open iris. gap 0 keeps
#   'touching allowed' as before: a 0.2 mm blade gap would also fail most inner-stop lenses of lookjob10, which the search
#   pushed right against the iris at full opening (an easy polish fix; for the post-training round). On the known
#   lenses the f/16 check rejects exactly the front-stop ones and two with the stop after the first element.
# - wide / front_free (author, Dec 2026, after rebuilding Zeiss US3958864 and the C/Y Distagon 28/2): the overall-length
#   (2.5 f), thickest-element (0.4 f) and soft-length limits are taken against max(f, 1.1 x the image diagonal), so a
#   lens shorter than 47.6 mm gets the room of a 47.6 mm one (a retrofocus 28/2 is ~4 f = 115 mm long; at exactly the
#   diagonal the production lens would still be 7 mm over); the front element is exempt from the 0.72 element steepness
#   (its deep meniscus is how a retrofocus works); the 0.95-of-a-hemisphere surface rule still applies to it.
# - end_stop (author, Dec 2026: 'limit the use of stop set at front'): layouts with the stop in front of the first element
#   or behind the last are drawn at `sample_weight` of their share in the random bank; the search will give them a fixed
#   handicap in the reward (set with the post-training round). Not a rule: such a lens may still pass.
BARS['lj11'] = dict(BARS['lj10'], wl_w=(0.5, 0.25, 0.25), ax=None, ax_um=dict(strict=80.0, look=120.0),
                    steep_soft=dict(start=0.60, w=0.5, ends=False), end_stop=dict(sample_weight=0.25), iris=dict(fno=16.0, gap=0.0),
                    wide=dict(diag_mm=43.27, k=1.1), manuf=dict(BARS['lj10']['manuf'], front_free=True))
# lj13 (author, Dec 2026, after an optical designer's review: the ray bundles did not use the full entrance pupil): vignetting is
# no longer a fixed assumption but follows from a relative-illumination floor. Relative illumination (RI) is the image
# irradiance at a field point over that on axis for a uniform object, computed as Zemax does: the area of the beam in
# image-space direction-cosine space (its projected solid angle), from real rays around the pupil rim (d line). Floor at
# the corner, in EV: ev0 at f-number n0, minus k EV per stop faster (plus k per stop slower), minus `ang` x the natural
# (cos^4) falloff beyond a reference half-field angle theta_ref (wide angles cannot avoid it; never tightened for narrow
# fields; ang = 1: the vignetting budget is the same at every focal length). Slower than f/4 the floor stops tightening
# (stops_slow_max): natural falloff, not vignetting, dominates there, and a 28 mm f/8 could otherwise never pass.
# At 0.7 field the floor is 0.49 x the corner value (falloff grows ~ with the square of the field). Each lens is
# then vignetted just down to its floor, never beyond the 'cal' pupils (0.75 x 1.0 at 0.7 field, 0.45 x 0.8 at the corner):
# meridional clipping first, sagittal from a meridional 0.75 on (the family through both calibrated pupils). The MTF, the
# lens diameters and every rule then use these pupils; a lens whose unvignetted RI is already below the floor fails (margin
# in EV). Rim rays that cannot pass the lens at all (total internal reflection) are light lost anyway: the unvignetted
# reference is then the largest pupil of the family that passes. With k = 0.5, ang = 1: f/1.2 -2.7, f/1.4 -2.5, f/2 -2.0,
# f/2.8 -1.5, f/4 and slower -1.0 EV at theta_ref (23.4 deg, a 50 mm on full frame); a 35 mm adds -0.4, a 24 mm -1.2.
BARS['lj13'] = dict(BARS['lj11'], ri=dict(ev0=-2.0, n0=2.0, k=0.5, stops_slow_max=2.0, ang=1.0, theta_ref_deg=23.4, field_pow=2.0, knee=0.75, nrim=32))
# lj14 (author, Dec 2026: 'adjust the manufacture rules based on established data'): the element rules recalibrated on 341
# real spherical primes of 3-10 elements (Optical Bench / photonstophotos.net files, US/JP/DE/... patents rebuilt with real
# sizes; glass snapped to the catalogue), each evaluated at its own focal length, f-number and field. Under lj11 only 30%
# passed the geometry, none of the 22 at f/1.4 or faster. Our clear apertures match the files' diameters (median 0.94 of
# them), so the limits are set on our own apertures:
# - steepness per surface on its own clear aperture, inner elements <= 0.85 (the old rule took the steepest curvature times
#   the element's larger aperture, > 1 for 10% of real menisci, i.e. not a geometry; real: 50% <= 0.61, 95% <= 0.82, 98% <= 0.87);
#   the front element stays free of it; the 0.95-of-a-hemisphere rule still applies to every surface;
# - edge >= 0.3 mm at the element's rim with each surface flat beyond its own clear aperture (how deep concave surfaces are
#   finished), no extra land: any land on top of our apertures fails real lenses fast (1.05 x clear: 75% -> 61%);
#   real: 88% pass alone (old: edge >= 0.5 mm at clear + 1 mm, both surfaces carried out to it: ~50%);
# - diameter / centre thickness <= 35 (real: 98% <= 32); the old diameter / thinnest point (edge included) <= 40 mixed the
#   edge into it (real 95% quantile 122);
# - glass centre >= 0.6 mm (real 2% quantile 0.63; old 0.8), glass edge >= 0.3 mm and air >= 0 at the rim, both with flats.
# Real lenses passing every geometry rule: 72% (lj11: 30%). The rest: thin rims, air gaps closing at our aperture, weak
# elements (POWER_MIN 0.15 kept: a design rule, not manufacturing), length. lj14r: the same on lj13 (RI floor).
_LIM14 = dict(glass_centre=0.6, glass_edge=0.3, air=0.0)
_MANUF14 = dict(steep=0.85, steep_own=True, edge=0.3, land=0.0, dt=35.0, dt_centre=True, front_free=True)
BARS['lj14'] = dict(BARS['lj11'], lim=_LIM14, flats=True, manuf=_MANUF14)
BARS['lj14r'] = dict(BARS['lj13'], lim=_LIM14, flats=True, manuf=_MANUF14)
def ri_floor_ev(fno, hf_deg, ri):
    """Corner relative-illumination floor in EV (negative) for f-number fno and half field hf_deg (tensors)."""
    stops = torch.clamp(2 * torch.log2(ri['n0'] / fno), min=-ri.get('stops_slow_max', 1e9))   # stops faster than n0 (negative if slower)
    c4 = lambda a: torch.cos(torch.deg2rad(a)) ** 4
    wide = torch.clamp(torch.log2(c4(torch.full_like(hf_deg, ri['theta_ref_deg'])) / c4(hf_deg)), min=0)
    return ri['ev0'] - ri['k'] * stops - ri['ang'] * wide
def vig_family(m, knee=0.75):
    """Pupil of the vignetting family at meridional scale m: (area fraction, sagittal scale). Passes (0.75, 1.0) and (0.45, 0.8)."""
    s = torch.where(m >= knee, torch.ones_like(m), 1 - (knee - m) * (0.2 / (knee - 0.45)))
    return m * s, s
def vig_m_of_frac(F, knee=0.75):
    """Inverse of vig_family's area fraction (for knee 0.75: s = 0.5 + 2m/3 below the knee)."""
    a = 0.2 / (knee - 0.45); b = 1 - knee * a                                        # s = b + a m below the knee
    m_lo = (-b + torch.sqrt(b * b + 4 * a * F)) / (2 * a)
    return torch.where(F >= knee, F, m_lo)
def rim_area(tr, frac, m, s, K):
    """Area in image-space direction-cosine space enclosed by the rays through the rim of the (m, s) pupil (NaN if any fails)."""
    a = torch.linspace(0, 2 * np.pi, K + 1)[:-1]
    P, D, ok, _ = tr(frac, s[:, None] * torch.cos(a)[None], m[:, None] * torch.sin(a)[None], 0)
    L, M_ = D[..., 0], D[..., 1]
    A = 0.5 * (L * torch.roll(M_, -1, 1) - torch.roll(L, -1, 1) * M_).sum(1).abs()
    return torch.where(ok.all(1), A, torch.full_like(A, float('nan')))
def ri_pupils(tr, fno, hf, BR, B):
    """lj13: per-lens pupils at 0.7 field and the corner set by the RI floor. Returns (m7, s7, mc, sc, info)."""
    ri = BR['ri']; K = ri.get('nrim', 32); one = torch.ones(B); A0 = rim_area(tr, 0.0, one, one, K)
    evc = ri_floor_ev(fno, hf, ri); res = {}
    for frac, cap, key in ((0.7, BR['pupil7'], '7'), (1.0, BR['corner'], 'c')):
        ev = evc * frac ** ri.get('field_pow', 2.0); flo = 2.0 ** ev; Fmin = cap[0] * cap[1]
        nat = rim_area(tr, frac, one, one, K) / A0                                    # unvignetted RI
        bad = torch.isnan(nat)
        if bool(bad.any()):                                                           # some rim rays cannot pass: largest passing pupil
            lo, hi = torch.full((B,), Fmin), torch.ones(B)
            for _ in range(12):
                mid = (lo + hi) / 2; mm = vig_m_of_frac(mid, ri['knee']); _, ss = vig_family(mm, ri['knee'])
                okm = ~torch.isnan(rim_area(tr, frac, mm, ss, K)); lo = torch.where(okm, mid, lo); hi = torch.where(okm, hi, mid)
            mm = vig_m_of_frac(lo, ri['knee']); _, ss = vig_family(mm, ri['knee'])
            nat = torch.where(bad, rim_area(tr, frac, mm, ss, K) / A0, nat); Fmax = torch.where(bad, lo, torch.ones(B))
        else: Fmax = torch.ones(B)
        RI = lambda Fr: (lambda mm: rim_area(tr, frac, mm, vig_family(mm, ri['knee'])[1], K) / A0)(vig_m_of_frac(Fr, ri['knee']))
        r0 = RI(torch.full((B,), Fmin))                                               # the calibrated pupil, traced
        capped = r0 >= flo                                                            # floor met with it: keep it
        need = ~capped & (nat >= flo)                                                 # open the pupil until the floor is met
        F3 = torch.where(capped, torch.full((B,), Fmin), Fmax)                        # infeasible lenses: widest pupil (and a negative margin)
        if bool(need.any()):
            lo, hi, rlo, rhi = torch.full((B,), Fmin), Fmax.clone(), r0, nat
            for _ in range(ri.get('bisect', 8)):
                mid = (lo + hi) / 2; rm = RI(mid); ge = torch.nan_to_num(rm, nan=-1.0) >= flo
                hi, rhi = torch.where(ge, mid, hi), torch.where(ge, rm, rhi); lo, rlo = torch.where(ge, lo, mid), torch.where(ge, rlo, rm)
            den = torch.where((rhi - rlo).abs() > 1e-12, rhi - rlo, torch.full_like(rlo, 1e-12))
            Fi = torch.minimum(torch.maximum(torch.nan_to_num(lo + (flo - rlo) * (hi - lo) / den, nan=0.0), lo), hi)   # interpolate in the last bracket
            F3 = torch.where(need, Fi, F3)
        m2 = vig_m_of_frac(F3, ri['knee']); fa2, s2 = vig_family(m2, ri['knee'])
        ri_at = torch.where(capped, r0, RI(F3))                                       # RI traced at the final pupil
        res[key] = dict(m=m2, s=s2, nat_ev=torch.log2(nat), ev=torch.log2(ri_at), floor_ev=ev, frac=fa2,
                        margin=torch.nan_to_num(torch.log2(nat) - ev, nan=-1.0))
    info = dict(ri_nat_ev=torch.stack([res['7']['nat_ev'], res['c']['nat_ev']], 1), ri_ev=torch.stack([res['7']['ev'], res['c']['ev']], 1),
                ri_floor_ev=torch.stack([res['7']['floor_ev'], res['c']['floor_ev']], 1), pupil_frac=torch.stack([res['7']['frac'], res['c']['frac']], 1),
                margin=torch.minimum(res['7']['margin'], res['c']['margin']))
    return res['7']['m'], res['7']['s'], res['c']['m'], res['c']['s'], info
def end_stop(T):
    """True for layouts whose stop is in front of the first element or behind the last."""
    return np.array([TOPOS[t][1] in (0, N) for t in np.atleast_1d(T)])
# back-focus groups (lookjob9): (low, high) mm, last lens surface to image; a spec with 5 columns carries its window
BF_GROUPS = ((15.0, 25.0), (25.0, 38.0), (38.0, 1e9)); BF_GROUP_NAMES = ('short (15-25 mm)', 'medium (25-38 mm)', 'long (>= 38 mm, SLR)')
def bf_group(bf_mm):
    """Back-focus group index (0, 1, 2) of a back focus in mm; -1 below 15 mm."""
    b = np.asarray(bf_mm, float); return np.where(b < 15.0, -1, np.where(b < 25.0, 0, np.where(b < 38.0, 1, 2)))
BAR_NAME = 'old'; BAR = BARS[BAR_NAME]
def mtf_score(o):
    """The MTF figure checked against the floors, per (axis t/s, 0.7 field t/s, corner t/s): the bar's weighted sum over
    the evaluated frequencies. Old bar: exactly the 20 lp/mm value (lookjob6-8)."""
    w = tuple(BAR['mtf_w'])
    if w == (0.0, 1.0, 0.0, 0.0): return o['mtf'][:, :6, 1]
    return (o['mtf'][:, :6, :] * torch.tensor(w, dtype=o['mtf'].dtype)).sum(-1)
def set_bar(name):
    """Switch the pass criteria for every later evaluate/prescreen (and core6's acceptance). Returns the bar."""
    global BAR, BAR_NAME
    BAR_NAME = name; BAR = BARS[name]; return BAR
TOPOS = [(cem, p) for cem in itertools.product((0, 1), repeat=N - 1) for p in range(N + 1) if not (1 <= p <= N - 1 and cem[p - 1])]
NT = len(TOPOS); TOPO_ID = {t: i for i, t in enumerate(TOPOS)}
def C_(e, side): return 2 * e + side
def layout(cem, p):
    """Surfaces as (curvature variable or None for the stop, thickness-after variable or 'bfl', medium after: glass slot or -1)."""
    s = []
    if p == 0: s.append((None, SB, -1))
    for e in range(N):
        if e == 0 or not cem[e - 1]: s.append((C_(e, 0), TH0 + e, e))
        if e < N - 1:
            if cem[e]: s.append((C_(e, 1), TH0 + e + 1, e + 1))
            elif p == e + 1: s += [(C_(e, 1), SA, -1), (None, SB, -1)]
            else: s.append((C_(e, 1), GAP0 + e, -1))
        elif p == N: s += [(C_(N - 1, 1), SA, -1), (None, 'bfl', -1)]
        else: s.append((C_(N - 1, 1), 'bfl', -1))
    return s, [i for i, x in enumerate(s) if x[0] is None][0]
LAYOUTS = [layout(*t) for t in TOPOS]
def name(t):
    """Readable layout: elements as letters, cemented ones joined, '|' = stop. E.g. Tessar + rear element = 'A B | CD E'."""
    cem, p = TOPOS[t]; out = '| ' if p == 0 else ''
    for e in range(N):
        out += LET[e]
        if e < N - 1: out += '' if cem[e] else (' | ' if p == e + 1 else ' ')
    return out + (' |' if p == N else '')
NAMES = [name(t) for t in range(NT)]
def used_mask(t):
    m = np.zeros(NV, bool); cem, p = TOPOS[t]
    for c, th, _ in LAYOUTS[t][0]:
        if c is not None: m[c] = True
        if th != 'bfl': m[th] = True
    return m
USED = np.stack([used_mask(t) for t in range(NT)])
def canon(X, T):
    """Unused variables -> canonical values: cemented front = joint curvature, unused gaps / stop distances = 0."""
    X = np.array(X, float); T = np.asarray(T)
    for t in np.unique(T):
        i = T == t; cem, p = TOPOS[t]
        for e in range(N - 1):
            if cem[e]: X[i, C_(e + 1, 0)] = X[i, C_(e, 1)]
        X[np.ix_(i, ~USED[t])] = np.where(np.arange(NV)[~USED[t]] < CV, X[np.ix_(i, ~USED[t])], 0.0)
    return X
def build(X, G, t):
    L, stop = LAYOUTS[t]; B = X.shape[0]; z = torch.zeros(B); air = torch.ones(B, 3); NDG = TG.NDF[G]
    curv = torch.stack([X[:, c] if c is not None else z for c, _, _ in L], 1)
    thick = torch.stack([X[:, th] if th != 'bfl' else z for _, th, _ in L], 1)
    n = torch.stack([NDG[:, m] if m >= 0 else air for _, _, m in L], 1)
    f, _ = efl_bfl(curv, thick, n); curv = curv * f[:, None]; thick = thick / f[:, None]
    _, bfl = efl_bfl(curv, thick, n); thick = torch.cat([thick[:, :-1], bfl[:, None]], 1)
    return curv, thick, n, stop, f
def entrance_pupil(curv, thick, n, stop):
    B = curv.shape[0]
    if stop == 0: return torch.zeros(B)
    def h_at_stop(y0, u0):
        Y, U = paraxial(curv, thick, n, 0, y0, u0, upto=stop); return Y[-1] + thick[:, stop - 1] * U[-1]
    return h_at_stop(torch.zeros(B), torch.ones(B)) / h_at_stop(torch.ones(B), torch.zeros(B))
def _eval_topo(x, gidx, t, spec, mtf=True, fingerprint=False, nray=None):
    """tessar_gen3.evaluate with the layout and stop position of topology t (same optics, same criteria)."""
    fmm, fno, hf = spec[:, 0], spec[:, 1], spec[:, 2]
    curv, thick, n, STOP, f0 = build(x, gidx, t); B, S = curv.shape; zep = entrance_pupil(curv, thick, n, STOP); d = 0.01
    tanh = torch.tan(torch.deg2rad(hf)); FAIL = []; BR = BAR
    nray = nray or BR.get('nray', 64)
    bf_lo, bf_hi = (spec[:, 3], spec[:, 4]) if spec.shape[1] >= 5 else (torch.full_like(fmm, BF_MIN_MM), None)
    def tr(fld_frac, px, py, w, record=False):
        O, Dd = TG.launch(zep, fno, hf * fld_frac, px, py); P_, D_, ok_, H_, f_ = trace(curv, thick, n, O, Dd, w, return_fail=True)
        if record: FAIL.append(f_.sum(1))
        return P_, D_, ok_, H_
    # vignetted pupils (meridional, sagittal scale) at 0.7 field and the corner, one per lens: the bar's fixed values, or
    # (lj13) set by the relative-illumination floor
    if BR.get('ri'): PU7M, PU7S, PUCM, PUCS, RINFO = ri_pupils(tr, fno, hf, BR, B)
    else: PU7M, PU7S, PUCM, PUCS = [torch.full((B,), float(v)) for v in (*BR['pupil7'], *BR['corner'])]; RINFO = None
    z0 = torch.zeros(B); dd = torch.full((B,), d)
    P0, _, ok0, H0 = tr(0.0, [0, 0, 1, -1, 0, 0], [1, 0.70710678, 0, 0, 1, -1], 0, True)
    P7, _, ok7, H7 = tr(0.7, torch.stack([z0, z0, z0], 1), torch.stack([PU7M, -PU7M, z0], 1), 0, True)
    P1, D1, ok1, H1 = tr(1.0, torch.stack([z0, z0, z0, dd, -dd, z0, z0, PUCS, -PUCS], 1), torch.stack([z0, dd, -dd, z0, z0, PUCM, -PUCM, z0, z0], 1), 0, True)
    my = D1[..., 1] / D1[..., 2]; mx = D1[..., 0] / D1[..., 2]
    PF = tr(1.0, [0], [0], 1)[0]; PC = tr(1.0, [0], [0], 2)[0]; PF7 = tr(0.7, [0], [0], 1)[0]; PC7 = tr(0.7, [0], [0], 2)[0]
    desc = torch.stack([P0[:, 0, 1], P0[:, 1, 1], (P7[:, 0, 1] + P7[:, 1, 1]) / 2 - P7[:, 2, 1],
                        -(P1[:, 1, 1] - P1[:, 2, 1]) / (my[:, 1] - my[:, 2]), -(P1[:, 3, 0] - P1[:, 4, 0]) / (mx[:, 3] - mx[:, 4]),
                        (P1[:, 0, 1] - tanh) / tanh, efl_bfl(curv, thick, n, 1)[1] - efl_bfl(curv, thick, n, 2)[1], PF[:, 0, 1] - PC[:, 0, 1]], 1)
    valid = ok0.all(1) & ok7.all(1) & ok1.all(1)
    H = torch.stack([H0, H7, H1], 0).max(0).values * BR['hfac']; c = curv; tk = thick
    sag = lambda cc, h: cc * h * h / (1 + torch.sqrt(torch.clamp(1 - (cc * h) ** 2, min=1e-12)))
    LIM = BR['lim']; marg = []; _inf = torch.full((B,), float('inf')); _gc, _ge, _ai = [_inf], [_inf], [_inf]
    for s in range(S - 1):
        glass = n[:, s, 0] > 1.0; h = torch.maximum(H[:, s], H[:, s + 1])
        if BR.get('flats'):                                                           # lj14: each surface turns flat outside its own clear aperture
            edge = (tk[:, s] + sag(c[:, s + 1], torch.minimum(h, H[:, s + 1])) - sag(c[:, s], torch.minimum(h, H[:, s]))) * fmm
        else:
            edge = (tk[:, s] + sag(c[:, s + 1], h) - sag(c[:, s], h)) * fmm
        ctr = tk[:, s] * fmm
        _gc.append(torch.where(glass, ctr, _inf)); _ge.append(torch.where(glass, edge, _inf))     # diagnostics only
        if s not in (STOP - 1, STOP): _ai.append(torch.where(glass, _inf, torch.minimum(ctr, edge)))
        if s in (STOP - 1, STOP):
            hi = H[:, STOP]; e_iris = (tk[:, s] + sag(c[:, s + 1], hi) - sag(c[:, s], hi)) * fmm
            air_m = torch.minimum(e_iris, edge) - LIM['air']
            if BR.get('iris'):                                                        # lookjob11: the iris must close to f/16 without touching glass
                r16 = H0[:, STOP] * torch.clamp(fno / BR['iris']['fno'], max=1.0)     # blade opening at f/16 (blades cover r16 .. full opening)
                e16 = (tk[:, s] + sag(c[:, s + 1], r16) - sag(c[:, s], r16)) * fmm
                air_m = torch.minimum(air_m, torch.minimum(e16, e_iris) - BR['iris']['gap'])
        else:
            air_m = torch.minimum(ctr - LIM['air'], edge - LIM['air'])
        marg.append(torch.where(glass, torch.minimum(ctr - LIM['glass_centre'], edge - LIM['glass_edge']), air_m))
    marg.append((0.95 - (H * c.abs()).max(1).values) * 10)
    marg.append(torch.where(f0 > 0, torch.ones(B), -torch.ones(B)))                 # positive focal length
    el = [s for s, (_, _, m) in enumerate(LAYOUTS[t][0]) if m >= 0]; lastb = el[-1] + 1
    bf = tk[:, lastb:].sum(1) * fmm; marg.append(bf - bf_lo)                         # real image with room behind the lens
    wd = BR.get('wide')                                                              # lj11: length limits against max(f, k x image diagonal)
    scl = torch.clamp(wd['k'] * wd['diag_mm'] / fmm, min=1.0) if wd else torch.ones(B)
    marg.append((BR['track_max_f'] * scl - tk.sum(1)) * fmm)                          # overall length
    marg.append(torch.stack([(BR['thick_max_f'] * scl - tk[:, s]) * fmm for s in el], 1).min(1).values)   # thickest element
    ph = torch.stack([(n[:, s, 0] - 1) * (c[:, s] - c[:, s + 1]) + (n[:, s, 0] - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / n[:, s, 0] for s in el], 1)
    marg.append((ph.abs().min(1).values - POWER_MIN) * 20)                            # every element does work
    if BR.get('manuf'):                                                               # lookjob10: elements that can be made
        mf = BR['manuf']; stm, edm, dtm, stv = [], [], [], []
        for s in el:                                                                  # glass element between surfaces s and s+1
            hc = torch.maximum(H[:, s], H[:, s + 1]); hm = hc + mf['land'] / fmm      # clear and mechanical (clear + land) semi-diameters, f units
            ca, cb = c[:, s].abs(), c[:, s + 1].abs()
            if mf.get('steep_own'): stv.append(torch.maximum(ca * H[:, s], cb * H[:, s + 1]))   # lj14: each surface on its own clear aperture
            else: stv.append(torch.maximum(ca, cb) * hc)                              # steepest curvature x the element's larger aperture
            stm.append(torch.ones(B) if (mf.get('front_free') and s == el[0]) else mf['steep'] - stv[-1])   # lj11: front element free of it
            if BR.get('flats'):                                                       # lj14: a surface is flat beyond its own clear aperture (+ land)
                r1 = torch.minimum(hm, H[:, s] + mf['land'] / fmm); r2 = torch.minimum(hm, H[:, s + 1] + mf['land'] / fmm)
            else: r1 = r2 = hm
            reach = (ca * r1 < 0.999) & (cb * r2 < 0.999)                             # a surface that cannot reach the mechanical diameter: no edge
            e_m = torch.where(reach, (tk[:, s] + sag(c[:, s + 1], r2) - sag(c[:, s], r1)) * fmm, torch.full_like(hm, -10.0))
            e_c = (tk[:, s] + sag(c[:, s + 1], hc) - sag(c[:, s], hc)) * fmm          # edge at the clear aperture
            edm.append(e_m - mf['edge'])                                              # edge at the mechanical diameter
            if mf.get('dt_centre'): dtm.append(tk[:, s] * fmm - 2 * hc * fmm / mf['dt'])   # lj14: diameter / centre thickness
            else: dtm.append(torch.minimum(tk[:, s] * fmm, e_c) - 2 * hc * fmm / mf['dt'])   # diameter / thinnest point at the clear aperture
        marg += [torch.stack(stm, 1).min(1).values * 10, torch.stack(edm, 1).min(1).values, torch.stack(dtm, 1).min(1).values]
    if bf_hi is not None: marg.append(bf_hi - bf)                                     # back focus within its group (lookjob9)
    marg += [torch.ones(B)] * (NMARG - len(marg))                                     # pad: fixed width for all layouts
    if RINFO is not None: marg.append(RINFO['margin'])                                # lj13: unvignetted RI at or above the floor (EV), last column
    _sp = dict(glass_ctr_min=torch.stack(_gc, 1).min(1).values, glass_edge_min=torch.stack(_ge, 1).min(1).values,
               air_min=torch.stack(_ai, 1).min(1).values)
    M = torch.stack(marg, 1); out = dict(desc=desc, margins=M, valid=valid & (M.min(1).values >= 0), rays_ok=valid, ray_fail=torch.stack(FAIL, 1).sum(1))
    out['bf_mm'] = bf; out['track_f'] = tk.sum(1); out['min_power'] = ph.abs().min(1).values
    out['pupils'] = torch.stack([PU7M, PU7S, PUCM, PUCS], 1)                         # (m, s) at 0.7 field and the corner
    # diagnostics (f units, per element in element order; shape (B, N) for every layout): curvatures, centre thickness and
    # clear semi-apertures of the front / back surface; and the tightest glass centre / glass edge / air spacing (mm)
    em = [LAYOUTS[t][0][s][2] for s in el]; z_ = lambda: torch.zeros(B, N)
    for k_, fn_ in (('el_c1', lambda s: c[:, s]), ('el_c2', lambda s: c[:, s + 1]), ('el_t', lambda s: tk[:, s]),
                    ('el_h1', lambda s: H[:, s]), ('el_h2', lambda s: H[:, s + 1])):
        a_ = z_(); a_[:, em] = torch.stack([fn_(s) for s in el], 1); out[k_] = a_
    out.update(_sp)
    if RINFO is not None: out.update({k: v for k, v in RINFO.items() if k != 'margin'})
    if BR.get('manuf'): out['steep_el'] = torch.stack(stv, 1)                         # per element, front to back (soft cost in lj11)
    if BR.get('track_soft') is not None: out['track_excess'] = torch.clamp(tk.sum(1) - (bf_lo / fmm + BR['track_soft'] * scl), min=0)   # lookjob10: soft length cost
    te = torch.zeros(B, N); te[:, [LAYOUTS[t][0][s][2] for s in el]] = tk[:, el]; out['thick_el'] = te   # element centre thickness / f
    himg = fmm * tanh; ff = 21.63 / himg
    out['lat_colour_um'] = torch.stack([(PF7[:, 0, 1] - PC7[:, 0, 1]).abs(), (PF[:, 0, 1] - PC[:, 0, 1]).abs()], 1) * fmm[:, None] * 1000 * ff[:, None]
    foci = torch.stack([efl_bfl(curv, thick, n, w)[1] for w in (0, 1, 2)], 1) * fmm[:, None]
    out['axial_colour_dof'] = (foci.max(1).values - foci.min(1).values) / (4 * TG.LAM_D_MM * fno ** 2)
    out['axial_colour_um'] = (foci.max(1).values - foci.min(1).values) / fno * 1000          # blur diameter at full aperture
    out['cra_deg'] = torch.rad2deg(torch.atan(torch.hypot(D1[:, 0, 0], D1[:, 0, 1]) / D1[:, 0, 2]))   # chief ray angle at the image corner
    gs = [s for s, (_, _, m) in enumerate(LAYOUTS[t][0]) if m >= 0]; gsl = [LAYOUTS[t][0][s][2] for s in gs]
    vol = torch.stack([np.pi * ((torch.maximum(H[:, s], H[:, s + 1]) * fmm + 1.0) ** 2) * tk[:, s] * fmm / 1000 for s in gs], 1)
    out['cost'] = (vol * TG.PRICE[gidx[:, gsl]]).sum(1); out['vol'] = vol.sum(1); out['diam_mm'] = 2 * H.max(1).values * fmm
    FR = (TG.N_DIAG / (2 * fmm * tanh))[:, None] * torch.tensor(TG.REL_FREQS)[None]; out['freqs'] = FR
    if mtf:
        fx, fy = TG.fib(nray); res = []
        for frac, sy, sx in ((0.0, torch.ones(B), torch.ones(B)), (0.7, PU7M, PU7S), (1.0, PUCM, PUCS)):
            Ps, Ds, oks = [], [], []
            for w in (0, 1, 2):
                P, Dd, ok, _ = tr(frac, fx[None] * sx[:, None], fy[None] * sy[:, None], w); Ps.append(P); Ds.append(Dd); oks.append(ok)
            res.append((torch.cat(Ps, 1), torch.cat(Ds, 1), torch.cat(oks, 1)))
        WW = BR.get('wl_w')
        if WW is None:
            P, Dd, ok = res[0]; sl = Dd[..., :2] / Dd[..., 2:3]; p = P[..., :2] - P[..., :2].mean(1, keepdim=True); u = sl - sl.mean(1, keepdim=True)
            dz = -(p * u).sum((1, 2)) / (u * u).sum((1, 2)); out['focus_shift'] = dz
        else:                                                                         # lookjob11: weighted wavelengths
            wr = torch.cat([torch.full((len(fx),), float(w)) for w in WW]); wr = wr / wr.mean()
            P, Dd, ok = res[0]; sl = Dd[..., :2] / Dd[..., 2:3]; wm = lambda v: (v * wr[None, :, None]).sum(1, keepdim=True) / wr.sum()
            p = P[..., :2] - wm(P[..., :2]); u = sl - wm(sl)
            dz = -(wr[None, :, None] * p * u).sum((1, 2)) / (wr[None, :, None] * u * u).sum((1, 2)); out['focus_shift'] = dz
        nu_c = 1.0 / (TG.LAM_D_MM * fno); q = torch.clamp(FR / nu_c[:, None], max=1.0); phi = torch.arccos(q)
        dl = 2 / np.pi * (phi - torch.cos(phi) * torch.sin(phi)); mt = []
        for P, Dd, ok in res:
            Q = (P[..., :2] + dz[:, None, None] * Dd[..., :2] / Dd[..., 2:3]) * fmm[:, None, None]
            if WW is None:
                Q = torch.where(ok[..., None], Q, torch.nan); Q = Q - torch.nanmean(Q, 1, keepdim=True)
                for ax in (1, 0):
                    ph = 2 * np.pi * FR[:, None, :] * Q[..., ax:ax + 1]
                    cs = torch.nanmean(torch.cos(ph), 1); sn = torch.nanmean(torch.sin(ph), 1); mt.append(torch.sqrt(cs ** 2 + sn ** 2) * dl)
            else:
                wk = torch.where(ok, wr[None], torch.zeros_like(wr[None])); ws = torch.clamp(wk.sum(1, keepdim=True), min=1e-12)
                Q = torch.where(ok[..., None], Q, torch.zeros_like(Q)); Q = Q - (wk[..., None] * Q).sum(1, keepdim=True) / ws[..., None]
                for ax in (1, 0):
                    ph = 2 * np.pi * FR[:, None, :] * Q[..., ax:ax + 1]
                    cs = (wk[..., None] * torch.cos(ph)).sum(1) / ws; sn = (wk[..., None] * torch.sin(ph)).sum(1) / ws
                    mt.append(torch.where(ws > 1e-12, torch.sqrt(cs ** 2 + sn ** 2) * dl, torch.full_like(dl, torch.nan)))
        out['mtf'] = torch.stack(mt, 1)
    if fingerprint:
        pt = torch.linspace(-1, 1, 9); fp = []
        for frac in (0.0, 0.5, 0.7, 1.0):
            sy, sx = {1.0: (PUCM, PUCS), 0.7: (PU7M, PU7S)}.get(frac, (torch.ones(B), torch.ones(B)))
            Pt = tr(frac, torch.zeros(B, 9), pt[None] * sy[:, None], 0)[0]; Ps = tr(frac, torch.tensor([0.25, 0.5, 0.75, 1.0])[None] * sx[:, None], torch.zeros(B, 4), 0)[0]; Pc = tr(frac, [0], [0], 0)[0]
            fp += [Pt[..., 1] - Pc[:, :, 1], Ps[..., 0]]
        out['fingerprint'] = torch.cat(fp, 1) * fmm[:, None]
    return out
EVAL_MAX = 131072     # at most this many designs per traced batch (bounds GPU memory; results do not depend on it)
def evaluate(X, G, T, S, **kw):
    """Evaluate a batch with mixed layouts (grouped by layout internally). T: numpy int array of topology ids."""
    X = TG.T(X, TG.DT); G = TG.T(G, torch.long); S = TG.T(S, TG.DT); T = np.asarray(T); B = len(T); out = None
    for t in np.unique(T):
        idx_all = np.flatnonzero(T == t)
        for j in range(0, len(idx_all), EVAL_MAX):
            idx = idx_all[j:j + EVAL_MAX]; it = torch.as_tensor(idx)
            o = _eval_topo(X[it], G[it], int(t), S[it], **kw)
            if out is None: out = {k: torch.empty((B,) + tuple(v.shape[1:]), dtype=v.dtype) for k, v in o.items()}
            for k, v in o.items(): out[k][it] = v
    return out
def powers(X, G, T):
    """Thin-lens power sign pattern per element ('+-|-+' style signature with the layout)."""
    X = np.asarray(X); nd = TG.NDVD[np.asarray(G)][..., 0]; ph = (nd - 1) * (X[:, 0:CV:2] - X[:, 1:CV:2]); out = []
    for i, t in enumerate(np.asarray(T)):
        s = NAMES[t]
        for e in range(N): s = s.replace(LET[e], '+-'[int(ph[i, e] < 0)])
        out.append(s)
    return out
CROWN = [i for i in TG.ALLOWED if TG.CAT[i]['vd'] > 50]; FLINT = [i for i in TG.ALLOWED if TG.CAT[i]['vd'] < 45]
def random_glasses(rng, n):
    """Half fully random allowed catalogue glasses, half a random crown/flint choice per element (lookjob10: the cut
    categories in tessar_gen3.CUT are never drawn)."""
    G = rng.choice(TG.ALLOWED, (n, N)); h = rng.random(n) < 0.5; cf = rng.random((n, N)) < 0.5
    G[h] = np.where(cf[h], rng.choice(CROWN, (int(h.sum()), N)), rng.choice(FLINT, (int(h.sum()), N))); return G
def random_designs(rng, n, T):
    """Random free 5-element designs (scale ~ f = 1): element power +-U(0.5,4) and shape factor U(-3,3) (thin-lens curvatures
    for its glass), centre thickness U(0.01, 0.10), air gaps and stop distances log-uniform 0.002-0.15. Cemented joints take
    the previous element's back curvature."""
    T = np.asarray(T); G = random_glasses(rng, n); nd = TG.NDVD[G][..., 0]
    phi = rng.uniform(0.5, 4, (n, N)) * rng.choice([-1, 1], (n, N)); sh = rng.uniform(-3, 3, (n, N)); k = phi / (nd - 1)
    X = np.zeros((n, NV)); X[:, 0:CV:2] = k * (sh + 1) / 2; X[:, 1:CV:2] = k * (sh - 1) / 2
    X[:, TH0:TH0 + N] = rng.uniform(0.01, 0.10, (n, N)); X[:, GAP0:NV] = np.exp(rng.uniform(np.log(0.002), np.log(0.15), (n, N + 1)))
    return canon(X, T), G, T
def prescreen(X, G, T, S):
    """Cheap paraxial pre-check of the lookjob6 physical rules (positive focal length, back focus, length, element
    thickness, centre thicknesses, element power). Every valid design passes it, so screening random designs with it
    before evaluate5() changes nothing but speed."""
    X = TG.T(X, TG.DT); G = TG.T(G, torch.long); S = TG.T(S, TG.DT); T = np.asarray(T); ok = np.zeros(len(T), bool)
    for t in np.unique(T):
        idx = np.flatnonzero(T == t); it = torch.as_tensor(idx); curv, thick, n, stop, f0 = build(X[it], G[it], int(t)); fmm = S[it, 0]
        Ls = LAYOUTS[int(t)][0]; el = [s for s, (_, _, m) in enumerate(Ls) if m >= 0]; lastb = el[-1] + 1; tk = thick; c = curv
        bfm = tk[:, lastb:].sum(1) * fmm; lo = S[it, 3] if S.shape[1] >= 5 else BF_MIN_MM
        good = (f0 > 0) & (bfm >= lo) & (tk.sum(1) <= BAR['track_max_f'])
        if S.shape[1] >= 5: good &= bfm <= S[it, 4]
        for s in range(tk.shape[1] - 1):
            ctr = tk[:, s] * fmm
            if s in el: good &= (ctr >= BAR['lim']['glass_centre']) & (tk[:, s] <= BAR['thick_max_f'])
            elif s not in (stop - 1, stop): good &= ctr >= BAR['lim']['air']
        ph = torch.stack([(n[:, s, 0] - 1) * (c[:, s] - c[:, s + 1]) + (n[:, s, 0] - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / n[:, s, 0] for s in el], 1)
        good &= ph.abs().min(1).values >= POWER_MIN
        ok[idx] = torch.nan_to_num(good.double(), nan=0).bool().cpu().numpy()
    return ok

evaluate6 = evaluate
