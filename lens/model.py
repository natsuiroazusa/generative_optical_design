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
import os, itertools, numpy as np, torch
from lens import glass as TG
from lens import aberr as _AB, manuf as _MF
from lens.rt import paraxial, efl_bfl, bfl_colours, trace, asph_sag, asph_surfaces
DEV = TG.DEV; N = 6; NV = 4 * N + 1; NV6 = NV; NMARG = 22
CV, TH0, GAP0, SA, SB = 2 * N, 2 * N, 3 * N, 4 * N - 1, 4 * N   # curvatures 0..2N-1, thicknesses, gaps, stop distances
LET = 'ABCDEFGH'[:N]
# lookjob6 physical rules (added after lookjob5 let virtual images, slab-thick elements and idle elements through)
BF_MIN_MM = float(os.environ.get('LENS_BF_MIN', 20.0))   # back focus: last lens surface to image, at least this (mm); owner 2026-12-20: 20 from lookjob17 on
TUNE_TRACK_W = float(__import__('os').environ.get('LJ_TRACK_W', 10.0))   # tune17: weight of the per-row length target (x the lookjob10 soft cost)
TRACK_MAX_F = 2.0     # first surface (stop included) to image, at most this many focal lengths
THICK_MAX_F = 0.3     # no element thicker (centre) than this many focal lengths
POWER_MIN = 0.15      # every element's own power in air at least this fraction of the system power
# lookjob16 form: element centre thickness / clear diameter, against the real lenses' medians for that sign of power
# (real13, this model's clear apertures: positive 0.167, negative 0.084). tix = mean over elements of ln(ratio / median):
# 0 = as thick as a typical real lens; real lenses' 95th percentile 0.60. Ours (lookjob15 good) median 0.69, i.e. 2x.
TIX_MED = (0.167, 0.084); TIX_P95 = 0.60
ABERR_ON = True   # lookjob16: criteria.polish turns the aberration profile off while it iterates (+40% evaluate time, unused there)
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
# lj15 (author, Dec 2026: the free-layout search's picks 'won't pass a physical check'): build floors. lj14's limits sit at
# the extremes of real lenses (so that real lenses pass), and the polish drives a design onto several of them at once: the
# search's 90 mm f/2.8 pick had 0.5 mm of air at the stop (no room for an iris), its 45 mm f/1.8 pick 1.0 mm there, a 0.32 mm
# edge and a 0.02 mm air gap; no real lens of the 238 is that tight on all three. The floors are the 25th percentiles of
# those 238 real lenses on our own clear apertures (the author's choice: the tighter of the two sets offered):
# - glass centre >= 1.2 mm (real 5% / 25% / median: 0.87 / 1.17 / 1.57) and glass edge >= 1.0 mm (0.57 / 1.04 / 1.56), also at
#   the mounting diameter;
# - air space at the stop, both sides together, >= 5.8 mm (2.6 / 5.8 / 12.0): the iris needs room. A stop in front of the
#   first element or behind the last has glass on one side only: half of it there. Folded into the stop's two air-space
#   margins (no new margin column);
# - air gaps away from the stop >= 0.05 mm (0.05 / 0.10 / 0.19): near-contact gaps are real (edge-contact mounting), so this
#   one stays at the 5th percentile.
# By construction a quarter of real lenses fail each floor; all of them together pass 49% of the 238 real lenses that pass
# lj14's geometry (about a third of the 341 rebuilt). Every good lens of the first three free-layout searches but 3 of 176 fails.
# lj15r: the same on lj14r (RI floor).
_LIM15 = dict(glass_centre=1.2, glass_edge=1.0, air=0.05)
_MANUF15 = dict(_MANUF14, edge=1.0)
BARS['lj15'] = dict(BARS['lj14'], lim=_LIM15, manuf=_MANUF15, stop_space=5.8)
BARS['lj15r'] = dict(BARS['lj14r'], lim=_LIM15, manuf=_MANUF15, stop_space=5.8)
# lj16 (lookjob15 plan, 2026-12-16; trials T6, T6b, T6c on the 238 real lenses): real fast wide lenses fail lj15 on the fixed
# 5.8 mm of iris room, not on MTF: at 24-28 mm that is a large share of the whole track. The room now scales with the focal
# length, min(5.8 mm, 0.106 f) (0.106 = the 25th percentile of stop air / f over the real lenses; 24 mm 2.5 mm, 50 mm 5.3 mm,
# 55 mm and up unchanged), and air gaps away from the stop may close to edge contact (air >= 0, as lj14), as real mounts do.
# Real lenses invalid / valid / look / good: lj15 122 / 79 / 28 / 9, lj16 110 / 87 / 31 / 10; the Nikkor 28/2 and the
# Distagon 28/2 become valid. lj16r: the same on lj15r (RI floor).
_LIM16 = dict(_LIM15, air=0.0)
BARS['lj16'] = dict(BARS['lj15'], lim=_LIM16, stop_space=dict(mm=5.8, per_f=0.106))
BARS['lj16r'] = dict(BARS['lj15r'], lim=_LIM16, stop_space=dict(mm=5.8, per_f=0.106))
# lj17 (2026-12-17; data: aggregate statistics of 238 real lenses rebuilt from patents, 151 of them
# credible rebuilds (axis MTF figure >= 0.3), and the 3,802 good lenses of the lookjob15 gate). Four changes on lj16:
# 1. Fast wide cells. No real 24-36 mm lens at f/2.8 or faster passed lj16 (0 of 36; 0 of the 24 credible), and our search
#    found none. Each missed 2-4 limits by small margins: corner sagittal MTF, distortion, lateral colour, thin small elements.
#    Per-spec weights (cell_w): wide ramps 0 -> 1 over half field 26 -> 31 deg (45 mm -> 36 mm), fast wide = wide x a ramp
#    over f/4 -> f/2.8; colour ramps over half field 26 -> 42 deg (45 mm -> 24 mm).
#    - corner sagittal MTF floor x 0.533 at full fast-wide weight (good 0.15 -> 0.08; real credible fast wides: median 0.097,
#      25th percentile 0.071); every other MTF floor unchanged;
#    - lateral colour limit x 3.5 and distortion limit x 2 at full colour weight (24 mm: 35 um, 3.0 %; 28 mm: 26 um, 2.5 %;
#      35 mm: 16 um, 1.8 %): both grow with the field angle in real wide lenses (fast wides: median 21 um, 2.15 %).
# 2. Glass floors scale with the element: centre >= 0.05 x clear diameter in [0.8, 1.2] mm, edge >= max(0.8 mm, 0.025 x
#    clear diameter) (edge also at the mounting diameter). lj15/16's fixed 1.2 / 1.0 mm sat at the 5th percentile of small
#    real elements (< 20 mm: centre 0.97, edge 0.89) and failed the small negatives of fast wides; large elements now need
#    thicker edges (96 mm: 2.4 mm, the owner's edge choice for lens #13, as mass15's EDGE_K).
# 3. The 0.9 field: MTF figures at 0.9 of the corner, pupils between the 0.7-field and corner pupils, floors between theirs
#    (good 0.2 t / s; lookjob15 gate picks #7 and #11 dipped to ~0.05 there and still passed).
#    Plus a floor on 20 lp/mm alone, tangential and sagittal, at the 0.9 field and the corner: good >= 0.08 (look 0.03).
#    The weighted figure hides a 20 lp/mm collapse when 10 / 40 lp/mm stay up (gate picks #7: corner sagittal 0.047,
#    #11: 0.9-field sagittal 0.039, both "good"). Every lj17-good real lens has >= 0.084 there (credible real lenses
#    overall: 10th percentile 0.03-0.05, so the floor is set on the good ones); removes 8% of the gate's lj17-good.
# 4. Sound form (owner, 2026-12-17: the designs are thick for their diameter and over-bent): glass depth (sum of element
#    centre thicknesses / largest clear diameter) <= 0.537 x exp(0.108 x elements) (real 95th percentile at each element
#    count: 0.83 at 4 elements, 1.14 at 7, 1.58 at 10; ours are 1.8x real at the median), and every element's |shape factor|
#    <= 7.1 at f/2.8 and faster, 14.0 slower (real 95th percentiles). Real lenses failing either: 11%; lookjob15 gate good: 74%.
# Real lenses good, lj16 -> lj17: 10 -> 18 of 238; fast wide (credible) 0 -> 6 of 24 (25%). lookjob15 gate good kept: 19%.
# See docs/BAR_LJ17.md for the cell tables.
# lj17r: the same on lj16r (RI floor). lj17x: measurement only (every lj17 number reported, none of the new rules binds).
_LJ17 = dict(field9=0.9, cells=dict(wide=(26.0, 31.0), fast=(4.0, 2.8), mtf=(1.0, 1.0, 1.0, 1.0, 1.0, 0.08 / 0.15), colour_hf=(26.0, 42.0), lat=3.5, dist=2.0),
             mtf20=dict(strict=0.08, look=0.03), edge_k=dict(k=0.025, min=0.8), centre_k=dict(k=0.05, min=0.8, max=1.2), form=dict(depth=(0.5371, 0.1081), bend=[(2.95, 7.1), (99.0, 14.0)]))
BARS['lj17'] = dict(BARS['lj16'], **_LJ17)
BARS['lj17r'] = dict(BARS['lj16r'], **_LJ17)
BARS['lj17x'] = dict(BARS['lj16'], field9=0.9, cells=dict(_LJ17['cells'], mtf=(1.0,) * 6, lat=1.0, dist=1.0),
                     form=dict(depth=(1e3, 0.0), bend=[(99.0, 1e3)]))
# lookjob16 (form): the same rules, plus the thickness index as a soft polish cost and as the quality number 'thick'
# (seqgen.quality). Polishing past passing continues until tix <= start and every element's tix_el <= el_start.
TIX_SOFT = dict(start=0.40, el_start=1.0, scale=0.20, w=1.0)
BARS['lj16f'] = dict(BARS['lj16'], tix_soft=TIX_SOFT, q_tix=True)
BARS['lj16rf'] = dict(BARS['lj16r'], tix_soft=TIX_SOFT, q_tix=True)
BARS['lj17f'] = dict(BARS['lj17'], tix_soft=TIX_SOFT, q_tix=True)      # lookjob16 default: lj17 + thickness index
BARS['lj17rf'] = dict(BARS['lj17r'], tix_soft=TIX_SOFT, q_tix=True)
BARS['lj17fa'] = dict(BARS['lj17f'], q_aberr=True)      # lookjob16: + the aberration profile as 16 more quality numbers
BARS['lj17rfa'] = dict(BARS['lj17rf'], q_aberr=True)
# lookjob17 option (owner's call, not decided 2026-12-19): the four field points (0, 0.7, 0.9, corner) miss contrast sags
# in between (fast wide walk plots: 20 lp/mm ~0.15 at 3-5 mm image height on a 'good' 24 mm f/2.4). 'dense' adds five
# field points; each must meet the floor interpolated in field between the axis, 0.7 and corner floors.
DENSE = (0.15, 0.3, 0.45, 0.6, 0.8)
BARS['lj17fad'] = dict(BARS['lj17fa'], dense=DENSE)
BARS['lj17rfad'] = dict(BARS['lj17rfa'], dense=DENSE)
BARS['lj17fadi'] = dict(BARS['lj17fad'], dense_flat=0.3)                  # stricter inner field: axis floor out to 0.3 field, then linear to 0.7
BARS['lj17rfadi'] = dict(BARS['lj17rfad'], dense_flat=0.3)
# lj18 (round B, owner 2026-12-21): lj17 + the manufacturability rules of lens.manuf ('mfg'): cemented groups of at most 3
# elements and at most one triplet, both power signs in every cemented group, no crossing of facing surfaces out to the
# mechanical edge. Every other rule and floor as the lj17 bar of the same suffix.
for _s in ('f', 'rf', 'fa', 'rfa', 'fad', 'rfad', 'fadi', 'rfadi'): BARS['lj18' + _s] = dict(BARS['lj17' + _s], mfg=_MF.MFG18, rim_h=32)   # rim_h: 32 rim rays per off-axis beam (0.7, 0.9 field, corner) for the clear apertures (checker: 360 rays agree within ~0.3%)
# lj18b (round B, owner 2026-12-22 "Yes, and fail on real light too", after the independent checker): lj18 plus
#   aim:        every beam and chief ray is aimed at the REAL stop (Newton on real rays through the surfaces in front of the
#               stop): the bar's beam shares (0.75 x 1.0 at 0.7 field, 0.45 x 0.8 at the corner) are ellipses on the real stop,
#               centred on the real chief ray, weighted by the light they carry (area in the incoming wave). Distortion and
#               lateral colour use the chief ray through the centre of the real stop (each colour aimed by itself).
#   real_light: the MTF of the light that really gets through: the whole stop, clipped by the clear apertures that the
#               judged beams set on every surface; it must meet the same floors (a fail, not only a report).
#   wide_ease:  for half fields 26-42.6 deg the floors are multiplied by k(x) in field x: 1 on axis, 0.97 from 0.3 to 0.6
#               field, 0.9 at the corner (the checker's calibration on the 238 real lenses: 22 of 25 real wides that pass
#               today pass under real-stop aiming, 24 under real light).
#   fine:       (owner 2026-12-22 "make the bar stricter", on the steep fall from 10 to 30 lp/mm) MTF at 30 lp/mm alone,
#               tangential and sagittal, at every judged field, at least k = 0.5 x that field's figure floor (axis 0.25,
#               0.7 field 0.15, corner 0.075 at the strict level), for the judged beams and the real light.
#   fine40:     (owner 2026-12-22, after the bar sheet) the same at 40 lp/mm with k = 1/3 (axis 0.167, 0.7 field 0.10, corner 0.05):
#               of 600 lj17 gate goods, 73 pass lj18b, 60 with this floor (the loss at 60 mm and longer; wides were already ~0).
FINE = (dict(freq=1.5, k=0.5), dict(freq=2.0, k=1 / 3))
WIDE_EASE = dict(hf=(26.0, 42.6), x=(0.0, 0.15, 0.3, 0.6, 1.0), k=(1.0, 0.99, 0.97, 0.97, 0.9))
for _s in ('f', 'rf', 'fa', 'rfa', 'fad', 'rfad', 'fadi', 'rfadi'): BARS['lj18b' + _s] = dict(BARS['lj18' + _s], aim=dict(iters=4), real_light=True, wide_ease=WIDE_EASE, fine=FINE)
# lj18be<s>: polish bars only. The 0.8 mm edge floor becomes 1.0 mm, the mass15 filter's edge, so the polish does not park lenses
# at 0.8 mm that mass15 then drops (manufacturability thread, 2026-12-22: 19 of 25 such losses kept, 22 of 24 controls unchanged).
for _s in ('fa', 'rfa', 'fadi', 'rfadi'): BARS['lj18be' + _s] = dict(BARS['lj18b' + _s], edge_k=dict(BARS['lj18b' + _s]['edge_k'], min=1.0))
# lj18be<s>5: the same with 512 polish rays (lj9's 128 let the polish fit its rays: fast wides at 0.9+ of the 30 / 40 lp/mm floors
# with 128 rays fell to 0.17 with 1,024; benchmark thread 2026-12-22). 'fadi' also polishes the verdict's dense fields.
for _s in ('fa', 'rfa', 'fadi', 'rfadi'): BARS['lj18be' + _s + '5'] = dict(BARS['lj18be' + _s], nray=512)
# lj18bes<s>: polish bars only, for lenses that already pass (a polish step of the bank search, not included). The polish stops at 1.15 x the floors, so 40 lp/mm
# stayed just above its low floor (owner, 2026-12-23: "ideas about poor 40lp/mm?"); here 30 lp/mm alone aims at the whole figure floor
# and 40 lp/mm at 0.9 of it. Never a verdict bar.
SHARP = (dict(freq=1.5, k=1.0), dict(freq=2.0, k=0.9))
for _s in ('fa', 'rfa', 'fadi', 'rfadi'): BARS['lj18bes' + _s] = dict(BARS['lj18be' + _s + '5'], fine=SHARP)
# lj19<s> (next bank, owner 2026-12-23 "watch out for the obsession of thick elements", length limits "1.2 times the focal length, 1.0 times
# for focal length >= 135", "a stricter 40 lp/mm floor from 150 mm up"): the lj18 bar of the same suffix plus
#   el_cap:    centre thickness / clear diameter of EVERY element at most cap(diameter in mm). The older rules look at the mean over the lens
#              or at the thickness against the focal length, so one very thick element of a long lens could pass.
#   len:       length (first surface to the sensor) at most k x focal length, k by focal length: (from mm, k). Below 50 mm there is no
#              limit here: long wides are judged by their corner light (a filter of the bank search, not included).
#   fine_long: 40 lp/mm alone at least 1/2 (not 1/3) of the figure floor from 150 mm up (polish bars that already aim higher keep their aim).
# The blur stage (lens.preopt.blur_first) holds el_cap and len too: without them there it made telephotos up to 3 x too thick and the polish
# could not thin them again (2026-12-23: 7 of 9 telephotos inside the cap with the rules in both stages, 0 of 9 before).
# aim['wide'] = (half field, steps, reach): beyond 24 mm (owner: "let's widen the limit to 14mm") the entrance pupil wanders by up to 2.5 of its
# radii at the corner. A Newton step moves a ray by at most 0.5, so 4 steps did not get there and the blur stage took everything past 2 for lost.
WIDE_AIM = (43.0, 12, 6.0)
EL_CAP = dict(d=(0.0, 20.0, 32.0, 50.0, 75.0, 120.0), k=(0.42, 0.42, 0.34, 0.30, 0.21, 0.19), soft=0.08)      # soft: the polish starts to push at (1 - soft) x the cap
LEN_LIM = dict(f=(49.5, 74.5, 134.5), k=(1.4, 1.2, 1.0), soft=0.03)      # a heavier length residual in the polish (x 4, x 10) gave no more good lenses: 9 and 11 of 40 starts, 11 at x 1
FINE_LONG = dict(f=149.5, freq=2.0, k=0.5)
# vig_long (owner 2026-12-23 "For longer lens imposing stricter vignetting rules"): the bar's beams let 36% of the light reach the corner, so
# the corner of a long lens was judged at about 1.7 x its f-number (a 400 mm f/4 looked better there than in the centre). From f[0] to f[1] mm
# (linear in the log of the focal length) the beams grow to 60% (f/2.8 and faster) or 75% (f/4 and slower) of the light in the corner; clear
# apertures, thickness and mass follow by themselves. Measured: four 300-400 mm f/4 lenses keep every rule up to 90% after a light polish (front
# glass + 4 to 10 mm at 75%); a 300 mm f/2.8 grows from 116 to 130 mm at 75%.
VIG_LONG = dict(f=(100.0, 200.0), fno=(2.8, 4.0), fast=(0.90, 1.0, 0.65, 0.93), slow=(0.95, 1.0, 0.79, 0.95))      # (m, s) at 0.7 field, (m, s) at the corner
for _k in [k for k in BARS if k.startswith('lj18b')]: BARS['lj19' + _k[4:]] = dict(BARS[_k], el_cap=EL_CAP, len=LEN_LIM, fine_long=FINE_LONG, vig_long=VIG_LONG, con_bar='lj19bfadi', aim=dict(BARS[_k]['aim'], wide=WIDE_AIM))
# lj19o*: the same for lenses already in the bank (owner's plan: the length and the brighter corners are hard for new lenses, a score for old ones):
# lj18b* + the per-element thickness only.
for _k in [k for k in BARS if k.startswith('lj18b')]: BARS['lj19o' + _k[4:]] = dict(BARS[_k], el_cap=EL_CAP, len=dict(LEN_LIM, k=(0.0,) * len(LEN_LIM['k'])), con_bar='lj19obfadi')
def pupils_of(BR, fmm, fno):
    """Beam scales of the bar per lens: (meridional, sagittal) at 0.7 field, then at the corner; tensors like fmm."""
    p = [torch.full_like(fmm, float(v)) for v in (*BR['pupil7'], *BR['corner'])]; vl = BR.get('vig_long')
    if not vl: return p
    w = (torch.log(fmm / vl['f'][0]) / np.log(vl['f'][1] / vl['f'][0])).clamp(0, 1); u = ((fno - vl['fno'][0]) / (vl['fno'][1] - vl['fno'][0])).clamp(0, 1)
    return [a + w * (x + u * (y - x) - a) for a, x, y in zip(p, vl['fast'], vl['slow'])]
def cap_ratio(BR, t_mm, d_mm):
    """Centre thickness of an element over the most that BR['el_cap'] allows at its clear diameter (tensors, mm)."""
    x, y = TG.T(BR['el_cap']['d'], TG.DT), TG.T(BR['el_cap']['k'], TG.DT); d = torch.nan_to_num(d_mm, nan=1.0, posinf=1e3).clamp(min=1e-3)
    i = (torch.searchsorted(x, d.contiguous(), right=True) - 1).clamp(0, len(x) - 2); w = ((d - x[i]) / (x[i + 1] - x[i])).clamp(0, 1)
    return t_mm / d / (y[i] + w * (y[i + 1] - y[i]))
def len_ratio(BR, track_f, fmm):
    """Length over the most that BR['len'] allows at this focal length (0 where there is no limit)."""
    k = torch.zeros_like(track_f)
    for f_, k_ in zip(BR['len']['f'], BR['len']['k']): k = torch.where(fmm >= f_, torch.full_like(k, k_), k)
    return torch.where(k > 0, track_f / k.clamp(min=1e-3), torch.zeros_like(k))
def form_parts(o, BR):
    """lj19: residuals of the per-element thickness and the length, (B, N + 1): 0 up to (1 - soft) of the limit, 1 at the limit."""
    r = [torch.clamp(o[q] - (1 - BR[b]['soft']), min=0) / BR[b]['soft'] for q, b in (('cap_q', 'el_cap'), ('len_q', 'len')) if q in o]
    return torch.clamp(torch.nan_to_num(torch.cat([v.reshape(len(v), -1) for v in r], 1), nan=20.0, posinf=20.0), max=20.0)
def stop_space(BR, fmm):
    """Iris room at the stop in mm (both sides together): a number (lj15), or min(mm, per_f x focal length) (lj16)."""
    s = BR['stop_space']
    return torch.clamp(fmm * s['per_f'], max=s['mm']) if isinstance(s, dict) else s
def _ramp(x, a, b):
    """0 at a, 1 at b, linear between (a > b allowed)."""
    return torch.clamp((x - a) / (b - a), 0.0, 1.0)
def cell_w(BR, fno, hf):
    """lj17: spec weights in [0, 1], (B, 3): wide (half-field ramp BR['cells']['wide'], degrees), fast wide (wide x the
    f-number ramp BR['cells']['fast'] = (f-number at 0, at 1)), and colour (half-field ramp BR['cells']['colour_hf'])."""
    ce = BR['cells']; ww = _ramp(hf, *ce['wide']); return torch.stack([ww, ww * _ramp(fno, *ce['fast']), _ramp(hf, *ce['colour_hf'])], 1)
def el_edge_floor(BR, h, fmm):
    """lj17: glass edge floor (mm) of an element of clear semi-aperture h (f units): max(min mm, k x clear diameter)."""
    ek = BR['edge_k']; return torch.clamp(2 * h * fmm * ek['k'], min=ek['min'])
def el_centre_floor(BR, h, fmm):
    """lj17: glass centre floor (mm): k x clear diameter, clamped to [min, max] mm."""
    ck = BR['centre_k']; return torch.clamp(2 * h * fmm * ck['k'], min=ck['min'], max=ck['max'])
def form_limit(BR, key, fno):
    """lj17: form limit `key` for each f-number from the bar's table of (f-number upper edge, limit) bins."""
    tab = BR['form'][key]; out = torch.full_like(fno, float(tab[-1][1]))
    for edge, lim in reversed(tab[:-1]): out = torch.where(fno <= edge, torch.full_like(fno, float(lim)), out)
    return out
def form_margins(BR, c, tk, H, H0, el, fmm, fno, hf):
    """lj17 sound form, per lens (scale-free numbers; margins >= 0 pass):
    depth = sum of element centre thicknesses / largest element clear diameter; limit a x exp(b x elements) (BR['form']['depth']
            = (a, b), real lenses' 95th percentile at each element count); margin = allowed - actual glass depth (mm)
    bend  = max over elements of |shape factor| (c1 + c2) / (c1 - c2) (capped at 50); limit by f-number bins (BR['form']['bend'])
    rim   = steepest |curvature x axial marginal height| over all surfaces, scaled to f/2 (x f-number / 2): reported only."""
    hc = torch.stack([torch.maximum(H[:, s], H[:, s + 1]) for s in el], 1); t = torch.stack([tk[:, s] for s in el], 1)
    c1 = torch.stack([c[:, s] for s in el], 1); c2 = torch.stack([c[:, s + 1] for s in el], 1); dc = c1 - c2
    q = torch.where(dc.abs() > 1e-9, ((c1 + c2) / torch.where(dc.abs() > 1e-9, dc, torch.ones_like(dc))).abs(), torch.full_like(dc, 50.0)).clamp(max=50.0)
    fo = BR['form']; dmax = 2 * hc.max(1).values; dep = t.sum(1) / dmax; a, b = fo['depth']; lim = a * float(np.exp(b * len(el)))
    return dict(form_depth=dep, form_td=(t / (2 * hc)).max(1).values, form_bend=q.max(1).values, form_rim=(c.abs() * H0).max(1).values * fno / 2,
                m_depth=(lim - dep) * dmax * fmm, m_bend=form_limit(BR, 'bend', fno) - q.max(1).values)
def mtf_floors(o, floor, ease=True):
    """Per-lens MTF floors (B, 6) at level `floor` (6,): the bar's floors, eased in fast wide cells (lj17: BAR['cells']['mtf']
    = multipliers at full fast-wide weight)."""
    fl = torch.as_tensor(floor, dtype=o['mtf'].dtype)[None].expand(o['mtf'].shape[0], 6)
    ce = BAR.get('cells')
    if ce and 'cell_w' in o: fl = fl * (1 + o['cell_w'][:, 1:2].to(fl.dtype) * (torch.tensor(ce['mtf'], dtype=fl.dtype)[None] - 1))
    if ease and 'ease' in o: fl = fl * torch.stack([wide_ease(o, x) for x in (0.0, 0.0, 0.7, 0.7, 1.0, 1.0)], 1)
    return fl
def wide_ease(o, x):
    """lj18b: floor multiplier (B,) at field fraction x (1 outside the wide band; BAR['wide_ease'])."""
    we = BAR['wide_ease']; k = float(np.interp(x, we['x'], we['k'])); return 1 + o['ease'].to(o['mtf'].dtype) * (k - 1)
def mtf9_floors(o, floor):
    """lj17: floors (B, 2 = t, s) at the 0.9 field, between the 0.7-field and corner floors (linear in field)."""
    fl = mtf_floors(o, floor, ease=False); a = (BAR['field9'] - 0.7) / 0.3; fl = fl[:, 2:4] + a * (fl[:, 4:6] - fl[:, 2:4])
    return fl * wide_ease(o, BAR['field9'])[:, None] if 'ease' in o else fl
def dense_floors(o, floor):
    """lookjob17 option 'dense': floors (B, nd, 2) at BAR['dense'] fields, linear in field between the axis, 0.7-field and corner floors."""
    fl = mtf_floors(o, floor, ease=False); out = []; flat = BAR.get('dense_flat', 0.0)   # 'dense_flat': the axis floor holds out to this field (stricter inner field)
    for frac in BAR['dense']:
        if frac <= 0.7: a = max(frac - flat, 0.0) / (0.7 - flat); v = fl[:, 0:2] + a * (fl[:, 2:4] - fl[:, 0:2])
        else: a = (frac - 0.7) / 0.3; v = fl[:, 2:4] + a * (fl[:, 4:6] - fl[:, 2:4])
        out.append(v * wide_ease(o, frac)[:, None] if 'ease' in o else v)
    return torch.stack(out, 1)
def dense_score(o):
    """lookjob17 option 'dense': the MTF figure (bar weights) at BAR['dense'] fields, (B, nd, 2)."""
    return (o['mtfd'] * torch.tensor(tuple(BAR['mtf_w']), dtype=o['mtfd'].dtype)).sum(-1)
def fine_parts(o, sfx, fm, f9, fd, rays):
    """lj18b 'fine': for each spec in BAR['fine'], MTF at its 'freq' (relative; 1.5 = 30 lp/mm full frame) alone, tangential and sagittal, at
    every judged field, against k x that field's figure floor (so it eases and interpolates with them). Returns (residual
    parts, pass (B,)). sfx '' = judged beams, '_rl' = real light."""
    parts = []; okf = torch.ones_like(rays); FI = BAR['fine']; FI = (FI,) if isinstance(FI, dict) else FI   # one spec or several (lj18b: 30 and 40 lp/mm)
    nz = lambda v, r: torch.where(r, torch.nan_to_num(v, nan=0.0), torch.zeros_like(v))
    for fi in FI:
        i = TG.REL_FREQS.index(fi['freq']); k = fi['k']
        kl = BAR.get('fine_long'); up = torch.ones_like(o['fmm']) if kl and 'fmm' in o else None                  # lj19: a higher floor for long lenses
        if up is not None and kl['freq'] == fi['freq'] and kl['k'] > k: up = torch.where(o['fmm'] >= kl['f'], up * kl['k'] / k, up)
        for key, fl in (('mtf', fm), ('mtf9', f9), ('mtfd', fd)):
            if fl is None or key + sfx not in o: continue
            v = o[key + sfx][..., i]; v = v[:, :6] if key == 'mtf' else v; f_ = k * fl
            if up is not None: f_ = f_ * up.view(-1, *([1] * (fl.dim() - 1)))
            v = nz(v, rays.view(-1, *([1] * (v.dim() - 1)))); parts.append((torch.clamp(f_ + 0.02 * k - v, min=0) / (0.05 * k)).flatten(1)); okf = okf & (v >= f_).flatten(1).all(1)
    return parts, okf
def mtf9_score(o):
    """lj17: the MTF figure (bar weights) at the 0.9 field, (B, 2 = t, s)."""
    return (o['mtf9'] * torch.tensor(tuple(BAR['mtf_w']), dtype=o['mtf9'].dtype)).sum(-1)
def mtf20_values(o):
    """lj17: MTF at 20 lp/mm alone, (B, 4) = 0.9 field t, s, corner t, s (checked against BAR['mtf20'])."""
    i = TG.REL_FREQS.index(1.0); return torch.cat([o['mtf9'][:, :, i], o['mtf'][:, 4:6, i]], 1)
def colour_dist_scale(o):
    """lj17: (lateral colour, |distortion|) limit multipliers per lens (B,), grown with the colour weight (BAR['cells'] 'lat', 'dist' at full weight)."""
    ce = BAR.get('cells'); B = o['valid'].shape[0]
    if not ce or 'cell_w' not in o: return torch.ones(B), torch.ones(B)
    wc = o['cell_w'][:, 2]; return 1 + wc * (ce['lat'] - 1), 1 + wc * (ce['dist'] - 1)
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
BF_GROUPS = ((BF_MIN_MM, 25.0), (25.0, 38.0), (38.0, 1e9)); BF_GROUP_NAMES = (f'short ({BF_MIN_MM:g}-25 mm)', 'medium (25-38 mm)', 'long (>= 38 mm, SLR)')
def bf_group(bf_mm):
    """Back-focus group index (0, 1, 2) of a back focus in mm; -1 below 15 mm."""
    b = np.asarray(bf_mm, float); return np.where(b < BF_MIN_MM, -1, np.where(b < 25.0, 0, np.where(b < 38.0, 1, 2)))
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
# Round B asphere rules (plan 2026-12-21, owner's defaults): at most 2 aspheric surfaces (3 from 10 elements on), departure
# from the sphere through the vertex and the rim of the clear aperture at most 0.5 mm (the usual measure for making an
# asphere). Optional (no_infl, off by default until the owner decides): no inflection inside the clear aperture (the
# profile's second derivative keeps the sign it has on axis); always counted as asph_inflect. A bar may override them with an 'asph' dict.
# Owner 2026-12-22: steepest slope of an aspheric surface inside its clear aperture at most slope_deg (40); reported as asph_slope_deg.
ASPH_LIM = dict(n_max=2, n_max_10=3, dep_mm=0.5, slope_deg=40.0, nr=16, no_infl=False)   # no_infl: off by default (65 of 117 real aspheric patents inflect); owner's call. slope_deg: owner 2026-12-22 (steepest slope on an aspheric surface inside the clear aperture)
def asph_margins(BR, c, asph, H, fmm, N_EL):
    """Margins of the asphere rules (>= 0 passes) and diagnostics: n_asph (count), asph_dep_mm (largest departure)."""
    lim = BR.get('asph', ASPH_LIM); B = c.shape[0]; S = c.shape[1]
    on = (asph.abs().amax(2) > 0)                                                     # (B, S)
    n_as = on.sum(1).to(c.dtype); nmax = lim['n_max_10'] if N_EL >= 10 else lim['n_max']
    r = torch.linspace(0, 1, lim['nr'])[None, None, :] * H[:, :S, None]               # (B, S, nr) heights inside each clear aperture
    a4, a6 = asph[..., 0:1], asph[..., 1:2]; r2 = r * r; cc = c[..., None]
    hh = H[:, :S, None]; zr = asph_sag(cc, a4, a6, hh)                                 # sag at the rim
    cr = 2 * zr / torch.clamp(hh * hh + zr * zr, min=1e-12)                               # sphere through vertex and rim
    zs = cr * r2 / (1 + torch.sqrt(torch.clamp(1 - cr * cr * r2, min=1e-12)))
    dep = (asph_sag(cc, a4, a6, r) - zs).abs().amax(2) * fmm[:, None]                    # (B, S) mm
    z2 = cc / torch.clamp(1 - cc * cc * r2, min=1e-9) ** 1.5 + 12 * a4 * r2 + 30 * a6 * r2 * r2   # second derivative of the sag
    sgn = torch.where(z2[..., :1] >= 0, 1.0, -1.0); infl = (z2 * sgn).amin(2) * H[:, :S]   # < 0: the profile turns over
    infl = torch.where(on & bool(lim.get('no_infl')), torch.clamp(infl, max=0.0) * 10, torch.zeros_like(infl))
    m_dep = torch.where(on, lim['dep_mm'] - dep, torch.full_like(dep, lim['dep_mm']))
    z1 = cc * r / torch.sqrt(torch.clamp(1 - cc * cc * r2, min=1e-9)) + 4 * a4 * r2 * r + 6 * a6 * r2 * r2 * r   # first derivative of the sag
    slope = torch.rad2deg(torch.atan(z1.abs().amax(2)))                                # (B, S) steepest slope inside the clear aperture, degrees
    sl_lim = lim.get('slope_deg', 90.0); m_sl = torch.where(on, (sl_lim - slope) / 20, torch.full_like(slope, 1.0))   # 2026-12-22 owner: ~40 deg on aspheres
    m = torch.minimum(torch.minimum((nmax - n_as) * 1.0, torch.minimum(m_dep.min(1).values * 2, infl.min(1).values)), m_sl.min(1).values)
    return dict(m_asph=m, n_asph=n_as, asph_dep_mm=torch.where(on, dep, torch.zeros_like(dep)).max(1).values,
                asph_slope_deg=torch.where(on, slope, torch.zeros_like(slope)).max(1).values,
                asph_inflect=(on & (z2 * sgn).amin(2).lt(0)).sum(1).to(c.dtype))
def layout_asph(A, t, f):
    """Round B aspheres. A (B, 2N, 2): A4, A6 of every element surface in X's units (column 2e = front of element e,
    2e + 1 = back; a cemented joint uses the back of the element in front), or None. Returns (B, S, 2) per traced surface,
    scaled with the build to f = 1 (A4 x f^3, A6 x f^5), or None when no design of the batch has an asphere: spherical
    batches then take exactly the old code path."""
    if A is None: return None
    A = TG.T(A, TG.DT)
    if not bool((A != 0).any()): return None
    L, _ = LAYOUTS[t]; z = torch.zeros(A.shape[0], 2)
    out = torch.stack([A[:, c] if c is not None else z for c, _, _ in L], 1)
    return out * torch.stack([f ** 3, f ** 5], 1)[:, None, :]
def entrance_pupil(curv, thick, n, stop):
    B = curv.shape[0]
    if stop == 0: return torch.zeros(B)
    def h_at_stop(y0, u0):
        Y, U = paraxial(curv, thick, n, 0, y0, u0, upto=stop); return Y[-1] + thick[:, stop - 1] * U[-1]
    return h_at_stop(torch.zeros(B), torch.ones(B)) / h_at_stop(torch.ones(B), torch.zeros(B))
RAY_BATCH = 2 ** 22   # at most this many rays (designs x rays) per traced pass: bounds GPU memory; results do not depend on it
def side_by_side(groups, B):
    """Ray groups (field fraction, x, y, colour), x and y (R,) or (B, R), put next to each other: x, y (B, R_all), field
    fraction and colour per ray (R_all,), and the slice of each group. A pass through the surfaces takes the same number of
    torch calls for one ray or a thousand, so evaluate() traces all fields and colours it can in one pass."""
    X, Y, R = [], [], []
    for _, x, y, _ in groups:
        x, y = (v[None].expand(B, -1) if v.dim() == 1 else v for v in (TG.T(x, TG.DT), TG.T(y, TG.DT))); X.append(x); Y.append(y); R.append(x.shape[1])
    e = np.cumsum(R); return (torch.cat(X, 1), torch.cat(Y, 1), TG.T(np.repeat([float(g[0]) for g in groups], R), TG.DT), TG.T(np.repeat([g[3] for g in groups], R), torch.long), [slice(int(b - r), int(b)) for b, r in zip(e, R)])
def in_batches(fn, B, R):
    """fn(slice of rays) -> tuple of tensors (B, rays, ...) or None, over R rays in passes of at most RAY_BATCH; joined along the rays."""
    n = max(1, RAY_BATCH // max(B, 1)); P = [fn(slice(a, a + n)) for a in range(0, R, n)]
    return P[0] if len(P) == 1 else tuple(None if q[0] is None else torch.cat(q, 1) for q in zip(*P))
def stop_aimer(curv, thick, n, STOP, zep, fno, hf, asph, AIM):
    """lj18b: rays aimed at the real stop. Returns (Rs, aim): Rs (B,) = stop semi-diameter that passes the axial beam
    f / N (real ray, d light; model units); aim(frac, tx, ty, w=0) -> (qx, qy, wt, err): entrance-pupil coordinates
    (TG.launch units) of the rays at field fraction frac that cross the stop plane at (tx, ty) x Rs, the light each one
    carries (1 / |d stop / d pupil|) and the largest miss / Rs. Newton with the Jacobian of real rays
    (AIM['iters'] steps without gradients, then one differentiable step, which gives the right first-order gradient).
    q0 = (qx, qy) starts next to the solution and takes one step instead of 'iters'; a list passed as `last` receives the
    coordinates before the last of the 'iters' steps, a start with which the same lens gets the same rays again.
    frac and w: one value, or a tensor (R,) with one per ray (rays of several fields and colours aimed together)."""
    B = curv.shape[0]; cS, tS, nS = curv[:, :STOP], thick[:, :STOP], n[:, :STOP]; aS = None if asph is None else asph[:, :STOP]
    def at_stop(frac, qx, qy, w):
        O, Dd = TG.launch(zep, fno, hf[:, None] * frac if torch.is_tensor(frac) else hf * frac, qx, qy)
        if STOP == 0: P_ = O + (-O[..., 2] / Dd[..., 2])[..., None] * Dd
        else: P_ = trace(cS, tS, nS, O, Dd, w, asph=aS, heights=None)[0]
        return P_[..., 0], P_[..., 1]
    Rs = at_stop(0.0, torch.zeros(B, 1), torch.ones(B, 1), 0)[1][:, 0].abs()
    steps = AIM.get('iters', 4); steps = max(steps, AIM['wide'][1]) if AIM.get('wide') and float(hf.max()) > AIM['wide'][0] else steps
    def aim(frac, tx, ty, w=0, q0=None, last=None):
        tx = torch.as_tensor(tx, dtype=TG.DT); ty = torch.as_tensor(ty, dtype=TG.DT)
        if tx.dim() == 1: tx = tx[None].expand(B, -1)
        if ty.dim() == 1: ty = ty[None].expand(B, -1)
        R = tx.shape[1]; Xt, Yt = tx * Rs[:, None], ty * Rs[:, None]; h = 1e-5; three = lambda v: v.repeat(3) if torch.is_tensor(v) else v
        with torch.no_grad():
            qx, qy = (tx.detach().clone(), ty.detach().clone()) if q0 is None else q0; Xd, Yd = Xt.detach(), Yt.detach()
            for _ in range(steps if q0 is None else 1):
                if last is not None: last[:] = [qx, qy]
                sx, sy = at_stop(three(frac), torch.cat([qx, qx + h, qx], 1), torch.cat([qy, qy, qy + h], 1), three(w))
                s0x, s0y = sx[:, :R], sy[:, :R]; a = (sx[:, R:2 * R] - s0x) / h; b = (sx[:, 2 * R:] - s0x) / h; c_ = (sy[:, R:2 * R] - s0y) / h; d_ = (sy[:, 2 * R:] - s0y) / h
                det = a * d_ - b * c_; ex, ey = s0x - Xd, s0y - Yd
                dqx = torch.nan_to_num((d_ * ex - b * ey) / det, nan=0.0, posinf=0.0, neginf=0.0).clamp(-0.5, 0.5)
                dqy = torch.nan_to_num((a * ey - c_ * ex) / det, nan=0.0, posinf=0.0, neginf=0.0).clamp(-0.5, 0.5)
                qx, qy = qx - dqx, qy - dqy
        sx, sy = at_stop(frac, qx, qy, w); ex, ey = sx - Xt, sy - Yt; ok = torch.isfinite(det) & (det.abs() > 1e-12)
        dt = torch.where(ok, det, torch.ones_like(det))
        qx = qx - torch.where(ok, (d_ * ex - b * ey) / dt, torch.zeros_like(ex)); qy = qy - torch.where(ok, (a * ey - c_ * ex) / dt, torch.zeros_like(ey))
        wt = torch.where(ok, 1.0 / dt.abs(), torch.zeros_like(dt))                    # pupil area per stop area (TG.launch units / Rs units)
        err = torch.nan_to_num(torch.hypot(ex, ey).detach().max(1).values / Rs.detach(), nan=1e9)
        return qx, qy, wt.detach(), err
    return Rs, aim
def _eval_topo(x, gidx, t, spec, mtf=True, fingerprint=False, nray=None, A=None, aim0=None, keep_aim=False, aperture_bar=None):
    """tessar_gen3.evaluate with the layout and stop position of topology t (same optics, same criteria).
    aperture_bar: evaluate with this real-light bar and return the physical stop radius in mm without switching BAR.
    keep_aim: out['aim_q'] (B, 2, R), where the aiming at the real stop stood before its last step (bars with `aim`); aim0:
    that of a lens next to each design, the aiming starts there (criteria: finite differences around one lens)."""
    fmm, fno, hf = spec[:, 0], spec[:, 1], spec[:, 2]
    curv, thick, n, STOP, f0 = build(x, gidx, t); B, S = curv.shape; zep = entrance_pupil(curv, thick, n, STOP); d = 0.01
    asph = layout_asph(A, t, f0)                                                     # round B: (B, S, 2) or None
    tanh = torch.tan(torch.deg2rad(hf)); BR = BAR if aperture_bar is None else BARS[aperture_bar]
    nray = nray or BR.get('nray', 64)
    bf_lo, bf_hi = (spec[:, 3], spec[:, 4]) if spec.shape[1] >= 5 else (torch.full_like(fmm, BF_MIN_MM), None)
    def shoot(groups, clip=None, heights=None):
        """Ray groups (field fraction, x, y, colour) through entrance-pupil points x, y, traced together: per group (P, D, ok, |h| (B, R, S) or None, fail)."""
        x_, y_, fr, w, sl = side_by_side(groups, B)
        def one(j): O, Dd = TG.launch(zep, fno, hf[:, None] * fr[j], x_[:, j], y_[:, j]); return trace(curv, thick, n, O, Dd, w[j], return_fail=True, asph=asph, clip=clip, heights=heights)
        q = in_batches(one, B, x_.shape[1]); return [tuple(None if v is None else v[:, j] for v in q) for j in sl]
    def tr(fld_frac, px, py, w): return shoot([(fld_frac, px, py, w)])[0][:4]
    # vignetted pupils (meridional, sagittal scale) at 0.7 field and the corner, one per lens: the bar's fixed values, or
    # (lj13) set by the relative-illumination floor
    if BR.get('ri'): PU7M, PU7S, PUCM, PUCS, RINFO = ri_pupils(tr, fno, hf, BR, B)
    else: PU7M, PU7S, PUCM, PUCS = pupils_of(BR, fmm, fno); RINFO = None
    z0 = torch.zeros(B); dd = torch.full((B,), d); AIM = BR.get('aim')
    GEO = [(0.0, [0, 0, 1, -1, 0, 0], [1, 0.70710678, 0, 0, 1, -1], 0),
           (0.7, torch.stack([z0, z0, z0], 1), torch.stack([PU7M, -PU7M, z0], 1), 0),
           (1.0, torch.stack([z0, z0, z0, dd, -dd, z0, z0, PUCS, -PUCS], 1), torch.stack([z0, dd, -dd, z0, z0, PUCM, -PUCM, z0, z0], 1), 0),
           (1.0, [0], [0], 1), (1.0, [0], [0], 2), (0.7, [0], [0], 1), (0.7, [0], [0], 2)]      # chief rays of the other colours (lj18b: each through the stop centre)
    if BR.get('rim_h'):                                                               # lj18 (2026-12-22, independent checker): clear apertures from the whole rim of
        th = torch.linspace(0, 2 * np.pi, int(BR['rim_h']) + 1)[:-1]; ct, st_ = torch.cos(th)[None], torch.sin(th)[None]   # the 0.7-field and corner beams, not only their
        k9 = (0.9 - 0.7) / 0.3; P9M, P9S = PU7M + k9 * (PUCM - PU7M), PU7S + k9 * (PUCS - PU7S)   # top and bottom rays (skew rays reach up to 8% further out); also the 0.9 field,
        GEO += [(f_, ps[:, None] * ct, pm[:, None] * st_, 0) for f_, ps, pm in ((0.7, PU7S, PU7M), (0.9, P9S, P9M), (1.0, PUCS, PUCM))]   # pupil linear between 0.7 field and corner (some fast wides peak there)
    fx = None; JUDGED, REAL = [], []                                                 # beams of the MTF: the judged ones, and the real light (whole stop)
    if mtf:
        fx, fy = TG.fib(nray); FLD = [(0.0, torch.ones(B), torch.ones(B)), (0.7, PU7M, PU7S), (1.0, PUCM, PUCS)]
        if BR.get('field9'):                                                          # lj17: also 0.9 field, pupil between 0.7 and the corner
            a9 = (BR['field9'] - 0.7) / 0.3; FLD.append((BR['field9'], PU7M + a9 * (PUCM - PU7M), PU7S + a9 * (PUCS - PU7S)))
        for frac in BR.get('dense', ()):                                              # lookjob17 option: more field points (pupils interpolated in field)
            if frac <= 0.7: a = frac / 0.7; FLD.append((frac, 1 + a * (PU7M - 1), 1 + a * (PU7S - 1)))
            else: a = (frac - 0.7) / 0.3; FLD.append((frac, PU7M + a * (PUCM - PU7M), PU7S + a * (PUCS - PU7S)))
        JUDGED = [(frac, fx[None] * sx[:, None], fy[None] * sy[:, None], 0) for frac, sy, sx in FLD]
        if AIM and BR.get('real_light'): REAL = [(frac, fx, fy, 0) for frac, _, _ in FLD]
    if AIM:                                                                           # lj18b: (x, y) above are positions on the REAL stop (x its radius); from here on in the entrance pupil
        Rs, aimq = stop_aimer(curv, thick, n, STOP, zep, fno, hf, asph, AIM); G_ = GEO + JUDGED + REAL; x_, y_, fr, w, sl = side_by_side(G_, B)
        def one_aim(j):
            last = [] if keep_aim else None; a, b, c_, e = aimq(fr[j], x_[:, j], y_[:, j], w[j], q0=None if aim0 is None else (aim0[:, 0, j], aim0[:, 1, j]), last=last); return a, b, c_, e[:, None], *(last if keep_aim else (None, None))
        qx, qy, wt, AERR, lx, ly = in_batches(one_aim, B, x_.shape[1])                 # AERR: largest miss per pass
        G_ = [(g[0], qx[:, j], qy[:, j], g[3]) for g, j in zip(G_, sl)]; WT = [wt[:, j] for j in sl]; g1, g2 = len(GEO), len(GEO) + len(JUDGED)      # WT: the light each ray carries
        GEO, JUDGED, REAL, WQ, WQ_RL = G_[:g1], G_[g1:g2], G_[g2:], WT[g1:g2], WT[g2:]
    Q_ = shoot(GEO, heights='rays'); (P0, _, ok0, h0, _), (P7, _, ok7, h7, _), (P1, D1, ok1, h1, _) = Q_[:3]; PF, PC, PF7, PC7 = [q[0] for q in Q_[3:7]]; ray_fail = sum(q[4].sum(1) for q in Q_[:3])
    H0, H7, H1 = (h.amax(1) for h in (h0, h7, h1))
    if BR.get('rim_h'): H7 = torch.maximum(H7, torch.maximum(Q_[7][3].amax(1), Q_[8][3].amax(1))); H1 = torch.maximum(H1, Q_[9][3].amax(1))
    my = D1[..., 1] / D1[..., 2]; mx = D1[..., 0] / D1[..., 2]
    BFL = bfl_colours(curv, thick, n)                                                # back focal distance in d, F, C
    desc = torch.stack([P0[:, 0, 1], P0[:, 1, 1], (P7[:, 0, 1] + P7[:, 1, 1]) / 2 - P7[:, 2, 1],
                        -(P1[:, 1, 1] - P1[:, 2, 1]) / (my[:, 1] - my[:, 2]), -(P1[:, 3, 0] - P1[:, 4, 0]) / (mx[:, 3] - mx[:, 4]),
                        (P1[:, 0, 1] - tanh) / tanh, BFL[:, 1] - BFL[:, 2], PF[:, 0, 1] - PC[:, 0, 1]], 1)
    valid = ok0.all(1) & ok7.all(1) & ok1.all(1)
    H = torch.stack([H0, H7, H1], 0).max(0).values * BR['hfac']; c = curv; tk = thick
    if asph is None: sg = lambda s_, h: c[:, s_] * h * h / (1 + torch.sqrt(torch.clamp(1 - (c[:, s_] * h) ** 2, min=1e-12)))
    else: sg = lambda s_, h: asph_sag(c[:, s_], asph[:, s_, 0], asph[:, s_, 1], h)      # round B: sag of surface s_ at height h (f units)
    LIM = BR['lim']; marg = []; _inf = torch.full((B,), float('inf')); _gc, _ge, _ai = [_inf], [_inf], [_inf]; _eds = {}
    for s in range(S - 1):
        glass = n[:, s, 0] > 1.0; h = torch.maximum(H[:, s], H[:, s + 1])
        if BR.get('flats'):                                                           # lj14: each surface turns flat outside its own clear aperture
            edge = (tk[:, s] + sg(s + 1, torch.minimum(h, H[:, s + 1])) - sg(s, torch.minimum(h, H[:, s]))) * fmm
        else:
            edge = (tk[:, s] + sg(s + 1, h) - sg(s, h)) * fmm
        ctr = tk[:, s] * fmm
        _gc.append(torch.where(glass, ctr, _inf)); _ge.append(torch.where(glass, edge, _inf)); _eds[s] = edge   # diagnostics only
        if s not in (STOP - 1, STOP): _ai.append(torch.where(glass, _inf, torch.minimum(ctr, edge)))
        if s in (STOP - 1, STOP):
            hi = H[:, STOP]; e_iris = (tk[:, s] + sg(s + 1, hi) - sg(s, hi)) * fmm
            air_m = torch.minimum(e_iris, edge) - LIM['air']
            if BR.get('iris'):                                                        # lookjob11: the iris must close to f/16 without touching glass
                r16 = H0[:, STOP] * torch.clamp(fno / BR['iris']['fno'], max=1.0)     # blade opening at f/16 (blades cover r16 .. full opening)
                e16 = (tk[:, s] + sg(s + 1, r16) - sg(s, r16)) * fmm
                air_m = torch.minimum(air_m, torch.minimum(e16, e_iris) - BR['iris']['gap'])
            if BR.get('stop_space'):                                                  # lj15: room for the iris; glass on one side only (front or end stop): half
                sp = ((tk[:, STOP - 1] if STOP >= 1 else 0.0) + (tk[:, STOP] if STOP <= S - 2 else 0.0)) * fmm
                air_m = torch.minimum(air_m, sp - stop_space(BR, fmm) * (0.5 if STOP in (0, S - 1) else 1.0))
        else:
            air_m = torch.minimum(ctr - LIM['air'], edge - LIM['air'])
        ge_lim = el_edge_floor(BR, h, fmm) if BR.get('edge_k') else LIM['glass_edge']      # lj17: floors scale with the element diameter
        gc_lim = el_centre_floor(BR, h, fmm) if BR.get('centre_k') else LIM['glass_centre']
        marg.append(torch.where(glass, torch.minimum(ctr - gc_lim, edge - ge_lim), air_m))
    marg.append((0.95 - (H * c.abs()).max(1).values) * 10)
    marg.append(torch.where(f0 > 0, torch.ones(B), -torch.ones(B)))                 # positive focal length
    el = [s for s, (_, _, m) in enumerate(LAYOUTS[t][0]) if m >= 0]; lastb = el[-1] + 1
    bf = tk[:, lastb:].sum(1) * fmm; marg.append(bf - bf_lo)                         # real image with room behind the lens
    wd = BR.get('wide')                                                              # lj11: length limits against max(f, k x image diagonal)
    scl = torch.clamp(wd['k'] * wd['diag_mm'] / fmm, min=1.0) if wd else torch.ones(B)
    marg.append((BR['track_max_f'] * scl - tk.sum(1)) * fmm)                          # overall length
    marg.append(torch.stack([(BR['thick_max_f'] * scl - tk[:, s]) * fmm for s in el], 1).min(1).values)   # thickest element
    ph = torch.stack([(n[:, s, 0] - 1) * (c[:, s] - c[:, s + 1]) + (n[:, s, 0] - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / n[:, s, 0] for s in el], 1)
    pw = _MF.signed_power(ph, TOPOS[t][0]) if BR.get('mfg') else ph.abs()            # manuf: the weakest element of a cemented group of one sign counts as negative power
    marg.append((pw.min(1).values - POWER_MIN) * 20)                                  # every element does work
    out_form = {}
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
            e_m = torch.where(reach, (tk[:, s] + sg(s + 1, r2) - sg(s, r1)) * fmm, torch.full_like(hm, -10.0))
            e_c = (tk[:, s] + sg(s + 1, hc) - sg(s, hc)) * fmm          # edge at the clear aperture
            edm.append(e_m - mf['edge'])                                              # edge at the mechanical diameter
            if mf.get('dt_centre'): dtm.append(tk[:, s] * fmm - 2 * hc * fmm / mf['dt'])   # lj14: diameter / centre thickness
            else: dtm.append(torch.minimum(tk[:, s] * fmm, e_c) - 2 * hc * fmm / mf['dt'])   # diameter / thinnest point at the clear aperture
        if BR.get('edge_k'): edm = [e + mf['edge'] - el_edge_floor(BR, torch.maximum(H[:, s], H[:, s + 1]), fmm) for e, s in zip(edm, el)]
        if BR.get('form'):                                                            # lj17: sound form (see form_margins), folded into the element columns
            FM = form_margins(BR, c, tk, H, H0, el, fmm, fno, hf); out_form.update(FM)
            dtm += [FM['m_depth'], FM['m_bend'] * 0.1]
        if asph is not None:                                                          # round B: asphere rules, folded into the element columns
            AM = asph_margins(BR, c, asph, H, fmm, N_EL=len(el)); out_form.update(AM); dtm += [AM['m_asph']]
        marg += [torch.stack(stm, 1).min(1).values * 10, torch.stack(edm, 1).min(1).values, torch.stack(dtm, 1).min(1).values]
    if BR.get('mfg'):                                                                 # manuf: gaps between facing surfaces out to the mechanical edge, group sizes
        mg_ = _MF.air_gaps(sg, tk, H, el, fmm, BR['mfg'], aspheric=asph is not None); out_form.update(mf_gap=mg_, mf_pair=_MF.pair_power(ph, TOPOS[t][0]))
        marg[-1] = torch.minimum(marg[-1], mg_.min(1).values if _MF.layout_ok(TOPOS[t][0], BR['mfg']) else torch.full((B,), -1.0))
    if BR.get('el_cap'):                                                              # lj19: every element against its own thickness limit, and the length limit
        cq = cap_ratio(BR, torch.stack([tk[:, s] for s in el], 1) * fmm[:, None], 2 * torch.stack([torch.maximum(H[:, s], H[:, s + 1]) for s in el], 1) * fmm[:, None])
        lq = len_ratio(BR, tk.sum(1), fmm); out_form.update(cap_q=cq, len_q=lq, fmm=fmm); marg[-1] = torch.minimum(marg[-1], (1 - torch.maximum(cq.max(1).values, lq)) * 10)
    if bf_hi is not None: marg.append(bf_hi - bf)                                     # back focus within its group (lookjob9)
    marg += [torch.ones(B)] * (NMARG - len(marg))                                     # pad: fixed width for all layouts
    if RINFO is not None: marg.append(RINFO['margin'])                                # lj13: unvignetted RI at or above the floor (EV), last column
    _sp = dict(glass_ctr_min=torch.stack(_gc, 1).min(1).values, glass_edge_min=torch.stack(_ge, 1).min(1).values,
               air_min=torch.stack(_ai, 1).min(1).values)
    M = torch.stack(marg, 1); out = dict(desc=desc, margins=M, valid=valid & (M.min(1).values >= 0), rays_ok=valid, ray_fail=ray_fail)
    out['bf_mm'] = bf; out['track_f'] = tk.sum(1); out['min_power'] = ph.abs().min(1).values
    out['pupils'] = torch.stack([PU7M, PU7S, PUCM, PUCS], 1)                         # (m, s) at 0.7 field and the corner
    # diagnostics (f units, per element in element order; shape (B, N) for every layout): curvatures, centre thickness and
    # clear semi-apertures of the front / back surface; and the tightest glass centre / glass edge / air spacing (mm)
    em = [LAYOUTS[t][0][s][2] for s in el]; z_ = lambda: torch.zeros(B, N)
    for k_, fn_ in (('el_c1', lambda s: c[:, s]), ('el_c2', lambda s: c[:, s + 1]), ('el_t', lambda s: tk[:, s]),
                    ('el_h1', lambda s: H[:, s]), ('el_h2', lambda s: H[:, s + 1])):
        a_ = z_(); a_[:, em] = torch.stack([fn_(s) for s in el], 1); out[k_] = a_
    a_ = z_(); a_[:, em] = torch.stack([_eds[s] for s in el], 1); out['el_edge_mm'] = a_   # glass edge at the clear aperture (mm)
    out.update(_sp); out.update({k: v for k, v in out_form.items() if not k.startswith('m_')})
    if A is not None and 'n_asph' not in out: out['n_asph'] = torch.zeros(B); out['asph_dep_mm'] = torch.zeros(B); out['asph_inflect'] = torch.zeros(B); out['asph_slope_deg'] = torch.zeros(B)   # same keys for every layout of a batch
    if BR.get('cells'): out['cell_w'] = cell_w(BR, fno, hf)                         # lj17: (wide, fast wide, colour) weights of the spec
    if BR.get('wide_ease'): out['ease'] = ((hf > BR['wide_ease']['hf'][0]) & (hf <= BR['wide_ease']['hf'][1])).to(curv.dtype)   # lj18b: wide band of the eased floors
    if RINFO is not None: out.update({k: v for k, v in RINFO.items() if k != 'margin'})
    if BR.get('manuf'): out['steep_el'] = torch.stack(stv, 1)                         # per element, front to back (soft cost in lj11)
    if BR.get('track_soft') is not None: out['track_excess'] = torch.clamp(tk.sum(1) - (bf_lo / fmm + BR['track_soft'] * scl), min=0)   # lookjob10: soft length cost
    if spec.shape[1] >= 6:                                                           # tune17: per-row length target (mm) in spec column 6 (NaN = none)
        tgt = spec[:, 5] / fmm; ex = torch.clamp(tk.sum(1) - torch.nan_to_num(tgt, nan=0.0), min=0); ex = torch.where(torch.isfinite(tgt), ex, torch.zeros_like(ex))
        ex = ex * TUNE_TRACK_W; out['track_excess'] = out['track_excess'] + ex if 'track_excess' in out else ex
    te = torch.zeros(B, N); te[:, [LAYOUTS[t][0][s][2] for s in el]] = tk[:, el]; out['thick_el'] = te   # element centre thickness / f
    tix_el = torch.stack([torch.log(torch.clamp(tk[:, s], min=1e-6) / torch.clamp(2 * torch.maximum(H[:, s], H[:, s + 1]), min=1e-6)
                          / torch.where(c[:, s] - c[:, s + 1] >= 0, torch.full((B,), TIX_MED[0]), torch.full((B,), TIX_MED[1]))) for s in el], 1)
    out['tix_el'] = tix_el; out['tix'] = tix_el.mean(1)                             # lookjob16: thickness index (see TIX_MED)
    if BR.get('q_aberr') and ABERR_ON: out['aberr'] = _AB.profile(curv, thick, n, zep, fmm, fno, hf, asph=asph)   # lookjob16: signed aberration profile (lens.aberr)
    himg = fmm * tanh; ff = 21.63 / himg
    out['lat_colour_um'] = torch.stack([(PF7[:, 0, 1] - PC7[:, 0, 1]).abs(), (PF[:, 0, 1] - PC[:, 0, 1]).abs()], 1) * fmm[:, None] * 1000 * ff[:, None]
    foci = BFL * fmm[:, None]
    out['axial_colour_dof'] = (foci.max(1).values - foci.min(1).values) / (4 * TG.LAM_D_MM * fno ** 2)
    out['axial_colour_um'] = (foci.max(1).values - foci.min(1).values) / fno * 1000          # blur diameter at full aperture
    out['cra_deg'] = torch.rad2deg(torch.atan(torch.hypot(D1[:, 0, 0], D1[:, 0, 1]) / D1[:, 0, 2]))   # chief ray angle at the image corner
    gs = [s for s, (_, _, m) in enumerate(LAYOUTS[t][0]) if m >= 0]; gsl = [LAYOUTS[t][0][s][2] for s in gs]
    vol = torch.stack([np.pi * ((torch.maximum(H[:, s], H[:, s + 1]) * fmm + 1.0) ** 2) * tk[:, s] * fmm / 1000 for s in gs], 1)
    out['cost'] = (vol * TG.PRICE[gidx[:, gsl]]).sum(1); out['vol'] = vol.sum(1); out['diam_mm'] = 2 * H.max(1).values * fmm
    FR = (TG.N_DIAG / (2 * fmm * tanh))[:, None] * torch.tensor(TG.REL_FREQS)[None]; out['freqs'] = FR
    if mtf:
        if AIM: assert BR.get('wl_w') is not None, 'aim needs the weighted-wavelength MTF (wl_w)'
        def beams(G, clip=None):                                                      # per field: (P x and y, D, ok) of every ray in the three colours, (B, 3 R) side by side
            x_, y_, fr, w, sl = side_by_side([(f_, x_, y_, w) for f_, x_, y_, _ in G for w in (0, 1, 2)], B)
            def one(j): O, Dd = TG.launch(zep, fno, hf[:, None] * fr[j], x_[:, j], y_[:, j]); P, Dd, ok, _ = trace(curv, thick, n, O, Dd, w[j], asph=asph, clip=clip, heights=None); return P[..., :2].clone(), Dd, ok
            q = in_batches(one, B, x_.shape[1]); return [tuple(v[:, a.start:c_.stop] for v in q) for a, c_ in zip(sl[::3], sl[2::3])]      # a field's three colours lie next to each other
        res = beams(JUDGED)
        WW = BR.get('wl_w')
        if WW is None:
            P, Dd, ok = res[0]; sl = Dd[..., :2] / Dd[..., 2:3]; p = P - P.mean(1, keepdim=True); u = sl - sl.mean(1, keepdim=True)
            dz = -(p * u).sum((1, 2)) / (u * u).sum((1, 2)); out['focus_shift'] = dz
        else:                                                                         # lookjob11: weighted wavelengths
            wr = torch.cat([torch.full((len(fx),), float(w)) for w in WW]); wr = wr / wr.mean()
            WRS = [wr[None] * q.repeat(1, 3) for q in WQ] if AIM else [wr[None]] * len(res)        # (B or 1, 3 R) light per ray
            P, Dd, ok = res[0]; sl = Dd[..., :2] / Dd[..., 2:3]; w0 = WRS[0][..., None]; wm = lambda v: (v * w0).sum(1, keepdim=True) / w0.sum(1, keepdim=True)
            p = P - wm(P); u = sl - wm(sl)
            dz = -(w0 * p * u).sum((1, 2)) / (w0 * u * u).sum((1, 2)); out['focus_shift'] = dz
        nu_c = 1.0 / (TG.LAM_D_MM * fno); q = torch.clamp(FR / nu_c[:, None], max=1.0); phi = torch.arccos(q)
        dl = 2 / np.pi * (phi - torch.cos(phi) * torch.sin(phi))
        def mtf_of(res, WRS):
          mt = []
          for (P, Dd, ok), wrf in zip(res, WRS if WW is not None else [None] * len(res)):
              Q = (P + dz[:, None, None] * Dd[..., :2] / Dd[..., 2:3]) * fmm[:, None, None]
              if WW is None:
                  Q = torch.where(ok[..., None], Q, torch.nan); Q = Q - torch.nanmean(Q, 1, keepdim=True)
                  for ax in (1, 0):
                      ph = 2 * np.pi * FR[:, None, :] * Q[..., ax:ax + 1]
                      cs = torch.nanmean(torch.cos(ph), 1); sn = torch.nanmean(torch.sin(ph), 1); mt.append(torch.sqrt(cs ** 2 + sn ** 2) * dl)
              else:
                  wk = torch.where(ok, wrf, torch.zeros_like(wrf)); ws = torch.clamp(wk.sum(1, keepdim=True), min=1e-12)
                  Q = torch.where(ok[..., None], Q, torch.zeros_like(Q)); Q = Q - (wk[..., None] * Q).sum(1, keepdim=True) / ws[..., None]
                  for ax in (1, 0):
                      ph = 2 * np.pi * FR[:, None, :] * Q[..., ax:ax + 1]
                      cs = (wk[..., None] * torch.cos(ph)).sum(1) / ws; sn = (wk[..., None] * torch.sin(ph)).sum(1) / ws
                      mt.append(torch.where(ws > 1e-12, torch.sqrt(cs ** 2 + sn ** 2) * dl, torch.full_like(dl, torch.nan)))
          return mt
        mt = mtf_of(res, WRS if WW is not None else None)
        out['mtf'] = torch.stack(mt[:6], 1)
        k9 = 8 if BR.get('field9') else 6
        if BR.get('field9'): out['mtf9'] = torch.stack(mt[6:8], 1)                   # lj17: (B, 2 = t, s, 4 freqs) at the 0.9 field
        if BR.get('dense'): out['mtfd'] = torch.stack(mt[k9:], 1).reshape(B, len(BR['dense']), 2, -1)   # (B, fields, t / s, freqs)
        del res, P, Dd, ok, p, u, sl                                # free the judged beams before the next ones are traced
        if REAL:                                                                      # lj18b: the same numbers for the real light ('_rl'), at the judged focus: the whole stop, clipped by every clear aperture
            CL = H.detach().clone(); CL[:, STOP] = Rs.detach(); RES_RL = beams(REAL, CL)          # the glass as the judged beams size it; the stop itself
            wr_rl = [torch.cat([torch.full((len(fx),), float(w)) for w in WW]) / float(np.mean(WW)) * q.repeat(1, 3) for q in WQ_RL]
            if aperture_bar is not None:
                out['stop_radius_mm'] = CL[:, STOP] * fmm
            mr = mtf_of(RES_RL, wr_rl); out['mtf_rl'] = torch.stack(mr[:6], 1)
            if BR.get('field9'): out['mtf9_rl'] = torch.stack(mr[6:8], 1)
            if BR.get('dense'): out['mtfd_rl'] = torch.stack(mr[k9:], 1).reshape(B, len(BR['dense']), 2, -1)
            lt = [(q * ok[:, :len(fx)]).mean(1) * torch.cos(torch.deg2rad(hf * frac)) for (P, Dd, ok), q, (frac, _, _) in zip(RES_RL, WQ_RL, FLD)]
            out['rl_light'] = torch.stack(lt, 1) / torch.clamp(lt[0], min=1e-30)[:, None]   # light that gets through (d), relative to the axis, per field of FLD
    if AIM: out['aim_err'] = AERR.amax(1)                    # lj18b: largest aiming miss, as a share of the stop radius
    if AIM and keep_aim: out['aim_q'] = torch.stack([lx, ly], 1)
    if fingerprint:
        pt = torch.linspace(-1, 1, 9); fp = []
        for frac in (0.0, 0.5, 0.7, 1.0):
            sy, sx = {1.0: (PUCM, PUCS), 0.7: (PU7M, PU7S)}.get(frac, (torch.ones(B), torch.ones(B)))
            Pt = tr(frac, torch.zeros(B, 9), pt[None] * sy[:, None], 0)[0]; Ps = tr(frac, torch.tensor([0.25, 0.5, 0.75, 1.0])[None] * sx[:, None], torch.zeros(B, 4), 0)[0]; Pc = tr(frac, [0], [0], 0)[0]
            fp += [Pt[..., 1] - Pc[:, :, 1], Ps[..., 0]]
        out['fingerprint'] = torch.cat(fp, 1) * fmm[:, None]
    return out
EVAL_MAX = 131072     # at most this many designs per traced batch (bounds GPU memory; results do not depend on it)
def evaluate(X, G, T, S, A=None, aim0=None, **kw):
    """Evaluate a batch with mixed layouts (grouped by layout internally). T: numpy int array of topology ids.
    A (B, 2N, 2) or None: round B even aspheres (see layout_asph). aim0 (B, 2, R) or None: where the aiming starts (_eval_topo)."""
    A = None if A is None else TG.T(A, TG.DT); X = TG.T(X, TG.DT); G = TG.T(G, torch.long); S = TG.T(S, TG.DT); T = np.asarray(T); B = len(T); out = None
    for t in np.unique(T):
        idx_all = np.flatnonzero(T == t)
        for j in range(0, len(idx_all), EVAL_MAX):
            idx = idx_all[j:j + EVAL_MAX]; it = torch.as_tensor(idx)
            k_ = kw if aim0 is None else dict(kw, aim0=aim0[it])
            o = _eval_topo(X[it], G[it], int(t), S[it], **k_) if A is None else _eval_topo(X[it], G[it], int(t), S[it], A=A[it], **k_)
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
    if BAR.get('mfg'): X = _MF.mix_signs(X, phi, nd, np.array([TOPOS[t][0] for t in T], int).reshape(len(T), N - 1))   # manuf: cemented groups start with both power signs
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
        wd = BAR.get('wide'); scl = torch.clamp(wd['k'] * wd['diag_mm'] / fmm, min=1.0) if wd else torch.ones_like(fmm)   # lookjob17: same scale as constraints() (was 2.5 f flat: cut 24 of 36 real fast wides)
        good = (f0 > 0) & (bfm >= lo) & (tk.sum(1) <= BAR['track_max_f'] * scl)
        if S.shape[1] >= 5: good &= bfm <= S[it, 4]
        for s in range(tk.shape[1] - 1):
            ctr = tk[:, s] * fmm
            if s in el: good &= (ctr >= BAR['lim']['glass_centre']) & (tk[:, s] <= BAR['thick_max_f'] * scl)
            elif s not in (stop - 1, stop): good &= ctr >= BAR['lim']['air']
        ph = torch.stack([(n[:, s, 0] - 1) * (c[:, s] - c[:, s + 1]) + (n[:, s, 0] - 1) ** 2 * tk[:, s] * c[:, s] * c[:, s + 1] / n[:, s, 0] for s in el], 1)
        good &= ph.abs().min(1).values >= POWER_MIN
        ok[idx] = torch.nan_to_num(good.double(), nan=0).bool().cpu().numpy()
    return ok

evaluate6 = evaluate
