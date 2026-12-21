# lens

Design of spherical camera lenses with 4 to 14 elements: a ray tracer, a rule set for buildable full-frame lenses, a
Levenberg-Marquardt polish, a trained diffusion network that proposes whole lenses for a spec, and a local GUI.

![A 90 mm f/2 five-element lens from the examples, with its MTF across the field](examples/lookjob17/12_90mm_f2_5el.png)

## What it does

- **Proposes lenses for a spec.** Give a focal length, f-number and element count (optionally the layout of cemented
  groups and stop, the field and the back-focus range). The network proposes whole prescriptions: radii,
  thicknesses, air spaces, glasses. Each proposal is pre-optimised, polished and checked with 1,024 rays per field;
  you get the lenses that pass, best first.
- **Checks a lens.** Every check of the rule set from a prescription: MTF across the field (tangential and sagittal),
  lateral and axial colour, distortion, the aberration profile, relative illumination, and the manufacturing rules
  (glass and air thickness, edge thickness, surface steepness, diameter to thickness, mass, back focus).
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

The network is a separate download (410 MB) from the
[v0.11.0 release](https://github.com/natsuiroazusa/generative_optical_design/releases/tag/v0.11.0):

```
curl -LO https://github.com/natsuiroazusa/generative_optical_design/releases/download/v0.11.0/seqgen17_102M.pt
sha256sum seqgen17_102M.pt            # compare with SHA256SUMS in the release
```

The file holds tensors only and loads with `torch.load(..., weights_only=True)`.

## Use

```
python -m lens design --f 85 --fno 2 --elements 7 --network seqgen17_102M.pt --n 64 --out designs/
python -m lens check examples/lookjob17/12_90mm_f2_5el.json      # every check, and the level: good / look / valid / invalid
python -m lens draw examples/lookjob17/12_90mm_f2_5el.json -o lens.png
python -m lens layouts 6                                          # layouts of the 6-element model, e.g. "AB C | D E F"
python -m lens glasses SF                                         # catalogue glasses matching "SF"
```

From Python:

```python
from lens import api, pipeline
net = pipeline.load('seqgen17_102M.pt')
res = pipeline.design(net, 85, 2.0, 7, n=64)          # dicts, best first: lens, level, headroom, ...
lens = res[0]['lens']
report = api.check(lens)                               # level, checks with values and limits, failed rules
gaps = api.air_gaps(lens)                              # smallest air gap per facing pair, out to the rim
api.draw(lens, 'lens.png')
print(lens.prescription())                             # a prescription in mm, as JSON
```

A prescription is JSON: focal length and f-number, then the elements front to back with the stop where it stands.
Radii in mm (null for flat), thickness and air spaces in mm, glasses by catalogue name or as {"nd", "vd"}. See
`examples/` and the docstring of `lens/api.py`.

The GUI: `python gui/server.py --net seqgen17_102M.pt` (or `gui/start.sh`, `gui/start.bat`); see `gui/README.md`.

## The rules

Full-frame image (43.3 mm diagonal) unless a half field is given; back focus at least 20 mm unless set. Levels:

- **good**: the MTF figure (a weighted mix of 10, 20 and 40 lp/mm, tangential and sagittal) above the good floor at
  every field position, including 0.9 of the field and 20 lp/mm on its own; colour, distortion and aberration profile
  within their limits; every manufacturing rule met.
- **look**: the same with a lower MTF floor.
- **valid**: buildable and traceable, but below the look floor.

The default rule set is `lj17fadi`; `lj17rfadi` adds a relative-illumination floor, and older rule sets stay
available (`api.check(lens, bar='lj14r')`). The limits were calibrated on aggregate statistics of real spherical
lenses. These are rules for a search, not a substitute for a tolerance analysis in commercial software.

## The network

`seqgen17_102M.pt`: a diffusion model with a transformer denoiser (`lens/seqgen15.py`), 102.4 million parameters
(width 1024, 8 layers, 16 heads), EMA weights. A lens is a sequence of tokens, one per element and one for the stop.
Conditioned on the spec, the layout and the quality asked for, it proposes the numbers of every token; it can also
complete a partial lens (keep some elements, propose the rest) and predicts which element can be removed.

Trained from scratch on 8 NVIDIA B200 GPUs for 208 minutes (3.0 billion rows) on a bank of lenses found by this
project's own search: 611k distinct good lenses, 623k hindsight rows (good lenses filed at a slower f-number), 8.58M
pre-optimised designs, 1.02M random valid designs, and 507k element-removal pairs. No real-lens prescriptions are in
the training data as such, but 166 of the good lenses (0.03%) come from an earlier search that started from real
lenses, and 8 of those are near-copies of a real lens. A check against 238 real lenses found no network proposal and
no example design close to any of them.

### Test results

On layouts and spec cells held out from training. A start is one network proposal taken through the pipeline
(`lens/pipeline.py`: pre-optimisation, a screen, a 30-step polish, the check); good means it passes the default rules.

| Held-out test                      | This network | Previous network (not released) |
|------------------------------------|--------------|---------------------------------|
| Good per start, 4-10 elements      | 0.222        | 0.190                           |
| Good per start, 11-14 elements     | 0.216-0.260  | not trained on 11-14            |
| Good per start, unseen spec cells  | 0.31         | 0.23                            |
| Valid starts                       | 60%          | 56%                             |

**Default ask.** From 6 elements up, the package asks the network for a good lens with all 16 aberration numbers
at 0 (`lens/seqgen15.py`, `default_want`; set `LJ_ASK_AB0=0` to turn it off). It needs no retraining. In a paired
test on held-out layouts (7,680 starts) good per start rose from 0.234 to 0.286; in a larger test at 4 to 10 elements
from 0.221 to 0.288. Four and five elements did a little worse with it, so they keep the plain good ask. The table
above was measured with the plain ask.

On a CPU a start takes about 6 seconds (8 starts at 50 mm f/2 with 8 elements: 49 s, one good and one look-level).

### Known limits

- **Fast wide angles**: none of 1,152 test starts at 24 to 28 mm and f/2 or faster ended as a good design.
- **Colour in fast lenses**: secondary axial colour stays high at f/2 and faster; the network does not place
  anomalous-dispersion glass deliberately.
- **Cemented pairs**: 3.0 per lens on average; 30% join two elements of the same sign of power.
- **Surfaces crossing at the rim**: in 2.4% of good designs, two surfaces across an air gap cross slightly near the
  rim. The rules do not check this; run `api.air_gaps` before building.
- **Fewer fast designs near 50 mm** pass than at longer focal lengths: the rules ask the same MTF at every focal length,
  and a 50 mm lens covers a wider field than a 90 mm one.
- **Total length** is not controlled.
- Raw proposals rarely pass on their own: the polish is part of the method.
- Spherical surfaces only. Designs are not toleranced. The MTF is geometric with a diffraction factor. The network's
  glass palette is a curated SCHOTT subset with relative prices.

## Examples

`examples/lookjob17/`: 10 designs picked from the held-out test, from a 90 mm f/2 with 5 elements to a 135 mm f/2
with 14, each as a JSON prescription, a Zemax .zmx file and a picture of the lens with its MTF across the field. Two
more picks were left out because neighbouring surfaces cross near the rim. `examples/lens_*.json` are two earlier
examples, good under the older rules (`bar='lj14r'`).

## How it works

- `lens/rt.py`, `lens/tokphys.py`: paraxial and real ray tracing in PyTorch (float64, batched), first- and
  third-order numbers of token rows.
- `lens/model.py`, `lens/models.py`: the lens model for any element count, layouts, evaluation and the rule sets.
- `lens/criteria.py`, `lens/basepolish.py`, `lens/preopt.py`: MTF floors, residuals, a batched Levenberg-Marquardt
  polish and the third-order pre-optimisation.
- `lens/tokens.py`, `lens/seqgen.py`, `lens/seqgen15.py`: lenses as tokens, structural moves, and the network.
- `lens/pipeline.py`: from a spec to checked lenses with the network, as in the held-out test.
- `lens/aberr.py`, `lens/seidel.py`, `lens/wave.py`, `lens/ghosts.py`, `lens/tolerance.py`, `lens/editsearch.py`:
  aberration profile, Seidel sums per surface, MTF from the wavefront, two-reflection ghosts, a tolerance Monte
  Carlo, and the aimed edit search the GUI uses (see `docs/METHODS.md`).

## Tests

```
python -m pytest -q           # CPU
```

## Credits and licence

Code and network weights: MIT (see LICENSE). Example designs in `examples/lookjob17/`: CC BY 4.0. Glass data:
SCHOTT optical glass catalogue. Patent examples in the GUI library come from published patent documents, each with
its number. The calibration of
the rules used aggregate statistics of lens prescriptions reconstructed by Bill Claff's Optical Bench
(photonstophotos.net); those prescriptions are not redistributed here. Much of the code was written with AI coding
assistants; the problem choices and the physics are the author's.
