# lens

Design of spherical camera lenses with a GPU ray tracer, a rule set for buildable full-frame lenses, a
Levenberg-Marquardt polish, and a transformer diffusion model that proposes lenses for a spec.

![A 45 mm f/1.8 six-element lens from the examples](examples/lens_45mm_f1.8_6el.png)

## What it does

- **Checks a lens.** Give a prescription (radii, thicknesses, glasses, stop position) and get every check of the
  rule set: MTF at the axis, 0.7 field and corner (tangential and sagittal), lateral and axial colour, distortion,
  relative illumination, and the manufacturing rules (glass and air thickness, edge thickness at the mounting diameter,
  surface steepness, diameter to thickness), with the rules a lens fails.
- **Draws a lens** with rays at three fields.
- **Proposes lenses for a spec** (focal length, f-number, element count, optionally the layout): starts from a trained
  network, or from random valid designs, are polished and checked with 1,024 rays per field.
- **Covers 3 to 10 spherical elements** in every arrangement of cemented groups and stop position.

## Install

```
python -m venv .venv && . .venv/bin/activate
pip install torch matplotlib          # CUDA build of torch on a GPU machine; the CPU build is enough to check lenses
pip install -e ".[test]"
```

## Use

```
python -m lens check examples/lens_90mm_f2.8_7el.json        # every check, and the level: good / look / valid / invalid
python -m lens draw examples/lens_90mm_f2.8_7el.json -o lens.png
python -m lens layouts 6                                     # layouts of the 6-element model, e.g. "AB C | D E F"
python -m lens glasses SF                                     # catalogue glasses matching "SF"
python -m lens design --f 85 --fno 2 --elements 6 --network net.pt --n 256 --out designs/
```

From Python:

```python
from lens import api
lens = api.load('examples/lens_45mm_f1.8_6el.json')
report = api.check(lens)                 # dict: level, checks with values and limits, failed rules, geometry
api.draw(lens, 'lens.png')
print(lens.prescription())               # back to a prescription (mm)
```

A prescription is JSON: focal length and f-number, then the elements front to back with the stop where it stands.
Radii in mm (null for flat), thickness and air spaces in mm, glasses by catalogue name or as {"nd", "vd"}. See
`examples/` and the docstring of `lens/api.py`. The lens is scaled to the focal length given; the image sits at
the paraxial focus.

## The rules

Full-frame image (43.3 mm diagonal) unless a half field is given. Levels:

- **good**: MTF figures (a weighted mix of 10, 20 and 40 lp/mm) above the good floor at every field, lateral and axial
  colour and distortion within their limits, and every manufacturing rule met.
- **look**: the same with a lower MTF floor.
- **valid**: buildable and traceable, but below the look floor.

The default rule set (`lj14r`) has manufacturing rules calibrated on about 340 real spherical lenses reconstructed
from patents, and a relative-illumination floor: a lens may vignette, but the light at the field corner must stay
above a floor that depends on the f-number, and the MTF is measured through the pupil that is actually open. Older
rule sets stay available (`check(lens, bar='lj11')`). These are design rules for a search, not a substitute for
a tolerance analysis in commercial software.

## How it works

- `lens/rt.py`: paraxial and real ray tracing in PyTorch (float64, batched over many lenses).
- `lens/model.py`, `lens/models.py`: the lens model for any element count, layouts, evaluation and the rule sets.
- `lens/criteria.py`, `lens/basepolish.py`: MTF floors, residuals and a batched Levenberg-Marquardt polish
  (layout and glasses fixed, finite-difference Jacobians).
- `lens/tokens.py`: a lens as a sequence of tokens (one per element and one for the stop), and structural moves
  (split an element, cement, remove).
- `lens/seqgen.py`: a transformer diffusion model over token sequences, conditioned on the spec and on the quality
  asked for. It was pretrained on about 70 million randomly generated valid lenses with 4 to 10 elements;
  post-training on lenses polished to pass the rules is under way.
- `lens/seidel.py`, `lens/wave.py`, `lens/ghosts.py`, `lens/tolerance.py`: Seidel aberrations per surface, MTF from
  the wavefront, two-reflection ghosts, and a tolerance Monte Carlo (analysis tools; see `docs/METHODS.md`).

## Status and limits

- The generator on its own is a modest search tool: most of its raw proposals are valid lenses but few pass the
  rules. Polishing its proposals is what produces good lenses. Its strength is reaching specs and layouts that
  known designs do not cover.
- Trained weights are not included yet.
- Spherical surfaces only; the glass catalogue is a curated SCHOTT subset with relative prices.
- The MTF is geometric with a diffraction factor, not a full wave-optics MTF (`lens/wave.py` has one for analysis).

## Tests

```
python -m pytest -q           # CPU, a few minutes
```

## Credits

Glass data: SCHOTT optical glass catalogue. The calibration of the manufacturing rules used lens prescriptions
reconstructed by Bill Claff's Optical Bench (photonstophotos.net); those prescriptions are not redistributed here.
Much of the code was written with AI coding assistants; the problem choices and the physics are the author's.

License: MIT (see LICENSE).
