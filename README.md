# lens

Design of spherical camera lenses with 4 to 14 elements: a ray tracer, a rule set for buildable full-frame lenses, a
Levenberg-Marquardt polish, a contrast hammer, a trained diffusion network that proposes whole lenses for a spec, and a
local GUI.

![A 90 mm f/1.8 six-element lens of network 19, with its MTF across the field](examples/net19/07_90mm_f1.8_6el.png)

## What it does

- **Proposes lenses for a spec.** Give a focal length (14 to 400 mm with network 19), f-number and element count
  (optionally the layout of cemented groups and stop, the field and the back-focus range). The network proposes whole
  prescriptions: radii, thicknesses, air spaces, glasses. Each proposal is pre-optimised, finished (polish or hammer)
  and checked with 1,024 rays per field; you get the lenses that pass, best first.
- **Raises the contrast of a lens that passes** (`python -m lens hammer`, `lens.hammer`): nudges and glass swaps, each
  re-optimised and kept only when the mean contrast over the picture rose and every rule still holds.
- **Checks a lens.** Every check of the rule set from a prescription: MTF across the field (tangential and sagittal),
  lateral and axial colour, distortion, the aberration profile, relative illumination, and the manufacturing rules
  (glass and air thickness, edge thickness, surface steepness, diameter to thickness, cemented groups, mass, back
  focus, length).
- **Checks the air gaps out to the rim** (`api.air_gaps`): the rules check air gaps on the axis; this finds
  neighbouring surfaces that cross between the clear aperture and the mechanical edge.
- **GUI** (`gui/`): a local web app on 127.0.0.1 to generate, edit, polish and inspect lenses: field MTF, spot
  diagrams, aberrations, near focus, bokeh, vignetting; Zemax .zmx and CODE V .seq export, .zmx import.

## Install

```
python -m venv .venv && . .venv/bin/activate
pip install torch                     # the CUDA build on a GPU machine; the CPU build works, slower
pip install -e ".[test]"
```

The network is a separate download (418 MB) from the
[v0.12.0 release](https://github.com/natsuiroazusa/generative_optical_design/releases/tag/v0.12.0):

```
curl -LO https://github.com/natsuiroazusa/generative_optical_design/releases/download/v0.12.0/seqgen19_104M.pt
sha256sum seqgen19_104M.pt            # compare with SHA256SUMS in the release
```

The file holds tensors only and loads with `torch.load(..., weights_only=True)`. Its licence is CC BY-NC 4.0
(`LICENSE-WEIGHTS`): research and other non-commercial use. The v0.11.0 network (`seqgen17_102M.pt`, MIT) still works
with this code. The hammer needs a C compiler (`cc`, `gcc` or `clang`; on Windows use WSL).

## Use

```
python -m lens design --f 85 --fno 2.8 --elements 7 --network seqgen19_104M.pt --n 32 --out designs/
python -m lens design --f 85 --fno 2.8 --elements 7 --network seqgen19_104M.pt --finisher hammer --out designs/
python -m lens hammer designs/candidate_1.json --seconds 10     # more contrast, rules held; writes ..._hammered.json
python -m lens check designs/candidate_1.json --bar lj19bfadi --sound   # network 19's verdict
python -m lens draw designs/candidate_1.json -o lens.png
python -m lens layouts 6                                          # layouts of the 6-element model, e.g. "AB C | D E F"
python -m lens glasses SF                                         # catalogue glasses matching "SF"
```

From Python:

```python
from lens import api, pipeline, hammer
net = pipeline.load('seqgen19_104M.pt')
res = pipeline.design(net, 85, 2.8, 7, n=32)          # dicts, best first: lens, level, headroom, sound, ...
lens = res[0]['lens']
report = api.check(lens, bar='lj19bfadi', sound=True)  # level, checks with values and limits, failed rules
better, info = hammer.run(lens, seconds=10)            # info: mean contrast before / after, passes
gaps = api.air_gaps(lens)                              # smallest air gap per facing pair, out to the rim
api.draw(lens, 'lens.png')
print(lens.prescription())                             # a prescription in mm, as JSON
```

A prescription is JSON: focal length and f-number, then the elements front to back with the stop where it stands.
Radii in mm (null for flat), thickness and air spaces in mm, glasses by catalogue name or as {"nd", "vd"}. See
`examples/` and the docstring of `lens/api.py`.

The GUI: `python gui/server.py --net seqgen19_104M.pt` (or `gui/start.sh`, `gui/start.bat`); see `gui/README.md`.

### Export for ray tracing

```sh
python -m lens export examples/net19/07_90mm_f1.8_6el.json --full-precision > precise.json
```

Use `lens.prescription(full_precision=True)` in Python to export directly from a design before rounding.
The default `lens.prescription()` still writes compact geometry. Both scale the lens to the requested focal
length and use paraxial back focus. Re-exporting a rounded file cannot recover the original design digits.

Full precision runs the Network 19 evaluation (`lj19bfadi`, 1,024 rays per field and colour, no weights needed).
It writes the physical `radius_mm` on the stop entry and `clear_semi_diam_mm` as [front, back] clipping radii
per element in mm. A cemented surface has the same radius in both pairs. These are the real-light limits for
this evaluation. Loading the file for another evaluation recomputes apertures from the design.

## The rules

Full-frame image (43.3 mm diagonal) unless a half field is given; back focus at least 20 mm unless set. Levels:

- **good**: the MTF figure (a weighted mix of 10, 20 and 40 lp/mm, tangential and sagittal) above the good floor at
  every field position, including 0.9 of the field and 20 lp/mm on its own; colour, distortion and aberration profile
  within their limits; every manufacturing rule met.
- **look**: the same with a lower MTF floor.
- **valid**: buildable and traceable, but below the look floor.

Network 19 is judged under `lj19bfadi` with the sound-form check (thickness index at most 0.60, thickest element at
most 0.25 x max(f, 47.6 mm)): the build rules of `lj18` (cemented groups, edge thickness at the mounting diameter,
surface steepness for manufacture, diameter to thickness, rays aimed at the real stop) plus a thickness limit per
element, a length limit by focal length and a higher 40 lp/mm floor for long lenses. `api.check` defaults to
`lj17fadi` (v0.11.0's rules); older rule sets stay available (`bar='lj14r'`, ...). The limits were calibrated on
aggregate statistics of real spherical lenses. These are rules for a search, not a substitute for a tolerance
analysis in commercial software.

## The network

`seqgen19_104M.pt` (network 19): a diffusion model with a transformer denoiser (`lens/seqgen15.py`), 104.4 million
parameters (width 1024, 8 layers, 16 heads), EMA weights. A lens is a sequence of tokens, one per element and one for
the stop. Conditioned on the spec, the layout and the quality asked for (including total length and four colour
limits), it proposes the numbers of every token; it can also complete a partial lens (keep some elements, propose the
rest) and predicts which element can be removed.

Trained from scratch on 8 NVIDIA B200 GPUs for about 80 minutes (1.5 billion rows) on a bank of lenses found by this
project's own search: 619k distinct good lenses from 14 to 400 mm, 229k hindsight rows, 9.56M pre-optimised designs,
714k random valid designs, and 8,451 variants of 53 published spherical camera-lens patents (shifted and re-polished;
about 0.13% of each training batch). No real-lens prescriptions are in the training data as such. Details, lineage
and checks: `docs/MODEL_CARD.md`.

### Test results

On layouts held out from training, 17,472 starts, 14 to 400 mm. A start is one network proposal taken through the
pipeline (`lens/pipeline.py`: pre-optimisation, the check, 30 polish steps for starts that do not pass yet, the check
again); good means it passes `lj19bfadi` with the sound-form check. Good per 100 starts, default ask:

| Held-out test                          | Network 19 | Previous network (round 18, not released) |
|----------------------------------------|------------|-------------------------------------------|
| All                                    | 29.2       | 23.2                                      |
| 21-135 mm                              | 30.4       | 25.0                                      |
| 14-21 mm (see the note below)          | 12.7       | 10.4                                      |
| 150-400 mm                             | 27.9       | 8.7                                       |
| Unseen spec cells                      | 27.2       | 24.5                                      |
| 24-28 mm at f/2 or faster (of 1,152)   | 13 good    | 13 good                                   |

**14-21 mm, corrected 2026-12-26.** The rules compute contrast as the geometric MTF times the diffraction limit of
the picture centre. At the edge of very wide lenses the beam is much narrower than at the centre, and there that
formula overrates contrast. With the MTF computed from the wavefront on the same beams, 68 of network 19's 130 good
14-21 mm lenses fall below a floor (almost all in the corner, tangential, at 30 or 40 lp/mm), so network 19's
14-21 mm figure is about 6 good per 100, not 12.7. The same check fails 15% of a sample of 234 good 24-35 mm lenses
and 3% of 90 at 40-135 mm. The rules in this release are unchanged; the example designs pass the wave calculation as
well (`examples/net19/README.md`).

**Default ask.** From 6 elements up, the package asks the network for a good lens with all 16 aberration numbers at
0 (`lens/seqgen15.py`, `default_want`; set `LJ_ASK_AB0=0` to turn it off). With the plain good ask network 19 scores
27.3 in the same test. Four and five elements keep the plain ask.

**On CPU.** The released pipeline took 120 starts at ten requests from 28 to 135 mm (5 to 10 elements, random
buildable layouts) to 45 good lenses under these rules, a median of 42 seconds a start on one CPU core. Fast normals
were the hard part: 50 mm f/2 gave none of 12.

### Known limits

- **Fast wide angles** remain rare: 13 good of 1,152 test starts at 24 to 28 mm and f/2 or faster.
- **Fast normals**: about 4 good per 100 starts at 45 to 60 mm and f/2 or faster.
- **Ultra-wide** (14 to 21 mm) passes at about a fifth of the rate of 21 to 135 mm once contrast is computed from
  the wavefront: about 6 against roughly 30 good per 100 (see the note under the test results).
- **Colour**: about one good lens in ten meets all four colour limits unasked.
- **Patents**: some training variants come from patents that may still be in force; check a design before building
  or selling it.
- **Surfaces crossing at the rim**: the rules check air gaps on the axis; run `api.air_gaps` before building.
- Raw proposals rarely pass on their own: the finishing step is part of the method.
- Spherical surfaces only. Designs are not toleranced. The MTF is geometric with a diffraction factor. The network's
  glass palette is a curated SCHOTT subset with relative prices.

## Examples

`examples/net19/`: 12 designs of network 19's held-out test, 18 to 400 mm, judged under its rules (`lj19bfadi` with
the sound-form check) and again by a wave calculation of the same rules, each as JSON with clear apertures, Zemax .zmx
and a picture with its MTF across the field (refreshed after v0.12.0; its README says what changed). `examples/lookjob17/`: 10 designs of the v0.11.0 network's held-out test, judged under its rules
(`lj17fadi`). `examples/lens_*.json` are two earlier examples, good under the older rules (`bar='lj14r'`).

## How it works

- `lens/rt.py`, `lens/tokphys.py`: paraxial and real ray tracing in PyTorch (float64, batched), first- and
  third-order numbers of token rows.
- `lens/model.py`, `lens/models.py`: the lens model for any element count, layouts, evaluation and the rule sets.
- `lens/criteria.py`, `lens/basepolish.py`, `lens/preopt.py`: MTF floors, residuals, a batched Levenberg-Marquardt
  polish and the third-order pre-optimisation.
- `lens/tokens.py`, `lens/seqgen.py`, `lens/seqgen15.py`: lenses as tokens, structural moves, and the network.
- `lens/pipeline.py`: from a spec to checked lenses with a network, by the procedure of that network's held-out test.
- `lens/hammer.c`, `lens/hammer.py`: the contrast hammer (one C file, no dependencies) and its wrapper.
- `lens/manuf.py`: the manufacturing rules of lj18 and later (cemented groups, rim gaps).
- `lens/aberr.py`, `lens/seidel.py`, `lens/wave.py`, `lens/ghosts.py`, `lens/tolerance.py`, `lens/editsearch.py`:
  aberration profile, Seidel sums per surface, MTF from the wavefront, two-reflection ghosts, a tolerance Monte
  Carlo, and the aimed edit search the GUI uses (see `docs/METHODS.md`).

## Tests

```
python -m pytest -q           # CPU
```

## Credits and licence

Code, including the hammer: MIT (`LICENSE`). Network 19 weights (`seqgen19_104M.pt`): CC BY-NC 4.0
(`LICENSE-WEIGHTS`); for commercial use, ask through the repository's issues. The v0.11.0 network
(`seqgen17_102M.pt`): MIT. Example designs in `examples/`: CC BY 4.0. Glass data:
SCHOTT optical glass catalogue. Patent examples in the GUI library come from published patent documents, each with
its number. The calibration of
the rules used aggregate statistics of lens prescriptions reconstructed by Bill Claff's Optical Bench
(photonstophotos.net); those prescriptions are not redistributed here. Much of the code was written with AI coding
assistants; the problem choices and the physics are the author's.
