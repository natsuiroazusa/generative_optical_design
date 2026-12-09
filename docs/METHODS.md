# Analysis methods beyond the pass criteria (branch `transformer`)

The pass criteria trace real rays (1,024 per wavelength for confirmation) and use a geometric MTF. Five additions,
each checked against something with a known answer before use. None of them changes what passes yet; they are
measurements to set limits from (as with the element rules: measure first, then calibrate on the author's verdicts).

| method | module | check | first numbers on real lenses |
|---|---|---|---|
| Seidel aberrations per surface | `lens/seidel.py` | spherical aberration at f/16 on random designs: median error < 5% (test); at f/8 on good lenses: correlation 0.99, slope 1.03 | see below |
| ghosts (two reflections, paraxial) | `lens/ghosts.py` | flat plate keeps the ray height; curved reflector matches the mirror equation exactly (tests) | see below |
| tolerance Monte Carlo | `lens/tolerance.py` | zero tolerance reproduces the nominal check; perturbation sizes stay inside the limits (tests) | see below |
| diffraction MTF from the wavefront | `lens/wave.py` | lens stopped to f/32: equals the diffraction-limited MTF within 0.01 (test) | see below |
| exact gradients (autodiff) | (no module) | autodiff and finite-difference Jacobians agree (95th percentile relative difference 3.5e-7) | not adopted, see below |

## Seidel aberrations

Per surface: spherical aberration, coma, astigmatism, field curvature, distortion, axial and lateral colour, from the
paraxial marginal and chief rays; `per_element` adds them up per element. Against real rays on good lookjob9 lenses
(300 per f-number; correlation, slope of real on Seidel):

| | f/8 | f/4.5 | f/2.8 | f/1.8 |
|---|---|---|---|---|
| spherical aberration (rim) | 0.99, 1.03 | 0.92, 0.89 | 0.73, 0.42 | 0.62, 0.26 |
| coma (0.7 field) | 0.74, 0.81 | 0.16, 0.25 | 0.15, 0.06 | -0.09, -0.25 |
| distortion (full field) | 0.65, 0.44 | 0.71, 0.50 | 0.79, 0.60 | 0.87, 0.60 |

As theory says: third order is exact for slow lenses and loses the amount, not the location, for fast ones, because a
corrected fast lens balances third order against higher orders. Use: where an aberration comes from (which element to
split, bend or re-glass), cheap pre-screening of slow designs; not the size of residual aberrations of fast lenses.
In 63 good f/1.8 lenses the element carrying the most third-order spherical aberration is the 3rd (27) or the 1st (23).

## Diffraction MTF

Wave MTF over geometric MTF, the weighted figure the floors check (12 good lenses per f-number; medians over the six
figures: axis T/S, 0.7 field T/S, corner T/S):

| | f/8 | f/4.5 | f/2.8 | f/1.8 |
|---|---|---|---|---|
| wave / geometric, axis | 1.03 | 1.05 | 1.02 | 1.01 |
| wave / geometric, 0.7 field | 1.12-1.17 | 1.07-1.09 | 1.05-1.07 | 1.04-1.06 |
| wave / geometric, corner | 1.14-1.18 | 1.08-1.17 | 1.06-1.09 | 1.03-1.12 |
| median headroom, geometric -> wave | 1.165 -> 1.214 | 1.158 -> 1.236 | 1.155 -> 1.181 | 1.093 -> 1.121 |
| would fail on the wave MTF | 0 | 0 | 0 | 1 of 12 |

The geometric MTF (spot times the diffraction limit) is pessimistic, most at slow apertures and off axis, as expected
for lenses near the diffraction limit; but not always (one f/1.8 lens passes on geometry and fails on the wave MTF).
Cost: about 3 s per design on one CPU core at a 32 x 32 pupil grid, three wavelengths; a GPU batch would make it a
confirmation step for finalists, not for every start. Before using it in the criteria, the floors would need
recalibrating on the 16 patent lenses with this MTF (they were set with the geometric one).

## Ghosts

328 good lenses (f/2.8, f/1.8, f/8): blur radius of the worst ghost (highest irradiance) at the sensor, quartiles
0.06 / 0.19 / 0.49 / 1.28 mm (10th / 25th / 50th / 75th percentile). For 54% the worst ghost is a sensor ghost (sensor
plus one lens surface). 58% have at least one ghost focused to under 0.5 mm. Assumptions that matter: 0.5% per coated
air-glass surface, 5% for the sensor, on-axis source, no vignetting of ghost light by the lens rims (so these are upper
bounds on how bad a ghost can be). Next: show a few of the worst and least ghosted lenses to the author and set the
limit from those verdicts, as for the element rules.

## Tolerance sensitivity

22 good lenses, 12 Monte Carlo trials each, radius +-0.2%, centre thickness and air spaces +-0.03 mm, refocused:

| | f/1.8 (6) | f/2.8 (8) | f/5.6 (8) |
|---|---|---|---|
| share of perturbed copies still good, median (worst lens) | 0.63 (0.42) | 0.58 (0.33) | 0.67 (0.17) |
| headroom nominal -> 10th percentile of trials, median | 1.105 -> 0.947 | 1.174 -> 1.021 | 1.178 -> 1.117 |

Headroom hardly predicts the yield (correlation 0.18 across the 22): sensitivity is information the current criteria
do not have. Not yet split by which criterion fails (MTF, colour, distortion or an element rule) after perturbation;
that breakdown comes first, before any yield target. Missing: tilts and decentring, glass tolerances.

## Exact gradients: not adopted

The polish (Levenberg-Marquardt) needs the full Jacobian. A design has 40 residuals and 25 variables, so reverse-mode
autodiff needs 40 backward passes and forward mode 25 passes: no cheaper than the 26 forward traces of the finite
differences, which are already accurate to ~1e-7. Measured on CPU: finite differences 14 s, autodiff 40 s for 6 designs.
Autodiff would pay off only for an optimizer that needs the gradient alone, which LM does not.
