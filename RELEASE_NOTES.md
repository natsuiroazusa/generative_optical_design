# v0.11.0: a network for 4 to 14 element lenses

This release adds a trained network that proposes spherical camera lenses with 4 to 14 elements for a
spec, a pipeline that turns its proposals into checked designs, and a local GUI.

## What's in it

- **Network** `seqgen17_102M.pt` (410 MB): a diffusion model with a transformer denoiser, 102.4 million
  parameters. For a focal length, f-number, field, back-focus range and element count it proposes a whole
  prescription: radii, thicknesses, air spaces, glasses, cemented groups and stop position, at the quality
  level you ask for. It can also complete a partial lens (keep some elements, generate the rest) and
  predicts which element can be removed.
- **Design pipeline** (`python -m lens design`, `lens/pipeline.py`): proposals are pre-optimised, screened,
  polished with a ray-traced Levenberg-Marquardt polish and checked against the rule set.
- **Default ask**: from 6 elements up the network is asked for a good lens with every aberration number at
  0. With no retraining this raised good per start from 0.234 to 0.286 in a paired held-out test (7,680
  starts), and from 0.221 to 0.288 at 4 to 10 elements in a larger one. 4 and 5 elements keep the plain
  ask. `LJ_ASK_AB0=0` turns it off.
- **Rim-gap check** (`api.air_gaps`): the smallest air gap between facing surfaces out to the clear
  aperture, to catch surfaces that cross near the rim.
- **GUI** (`gui/`): a local web app (127.0.0.1 only) to generate, edit, polish and inspect lenses: field
  MTF, spot diagrams, aberrations, near focus, bokeh, vignetting. Imports and exports Zemax .zmx.
- **10 example designs** from the held-out test (`examples/lookjob17/`), from a 90 mm f/2 with 5 elements
  to a 135 mm f/2 with 14 elements, each with a field MTF plot and a .zmx file.

## Training

Trained from scratch on 8 NVIDIA B200 GPUs for 208 minutes, 3.0 billion rows, on a bank of lenses found
by this project's own search: 611k distinct good lenses, 623k hindsight rows (good lenses filed at a
slower f-number), 8.58M pre-optimised designs and 1.02M random valid designs, plus 507k element-removal
pairs. No real-lens prescriptions are in the training data as such, but 166 of the good lenses (0.03%)
come from an earlier search that started from real lenses, and 8 of those are near-copies of a real lens.
A check against 238 real lenses found no network proposal and no example design close to any of them.

## Test results

On layouts and spec cells held out from training, with the plain good ask. A start is one network
proposal taken through pre-optimisation and polish; good means it passes every check of the default
rule set (image quality across the field, colour, distortion and build rules).

| Held-out test                      | This network | Previous network (not released) |
|------------------------------------|--------------|---------------------------------|
| Good per start, 4-10 elements      | 0.222        | 0.190                           |
| Good per start, 11-14 elements     | 0.216-0.260  | not trained on 11-14            |
| Good per start, unseen spec cells  | 0.31         | 0.23                            |
| Valid starts                       | 60%          | 56%                             |

## Known limits

- **Fast wide angles**: none of 1,152 test starts at 24 to 28 mm and f/2 or faster ended as a good design.
- **Colour in fast lenses**: secondary axial colour stays high at f/2 and faster; the network does not
  place anomalous-dispersion glass deliberately.
- **Cemented pairs**: 3.0 per lens on average; 30% join two elements of the same sign of power.
- **Surfaces crossing at the rim**: in 2.4% of good designs, two surfaces across an air gap cross slightly
  near the rim. The rules do not check this; run `api.air_gaps` before building.
- **Fewer fast designs near 50 mm** pass than at longer focal lengths: the rules ask the same MTF at
  every focal length, and a 50 mm lens covers a wider field than a 90 mm one.
- **Total length** is not controlled.
- Raw proposals rarely pass on their own: the polish is part of the method. On a CPU a start takes about
  6 seconds through the whole pipeline; a GPU runs thousands of starts per batch.
- Spherical surfaces only. Designs are not toleranced. The MTF is geometric with a diffraction factor.
  The network's glass palette is a curated SCHOTT subset with relative prices.

## Install and first design

    git clone https://github.com/natsuiroazusa/generative_optical_design
    cd generative_optical_design
    python -m venv .venv && . .venv/bin/activate
    pip install torch             # CUDA build on a GPU machine
    pip install -e ".[test]"
    curl -LO https://github.com/natsuiroazusa/generative_optical_design/releases/download/v0.11.0/seqgen17_102M.pt
    python -m lens design --f 50 --fno 2 --elements 8 --network seqgen17_102M.pt --n 64 --out designs/
    python gui/server.py --net seqgen17_102M.pt

## Not included

- The training bank (about 10 GB). It may follow as a separate dataset, without the 166 rows inherited
  from the earlier search.
- The real lenses used to calibrate the build rules and to evaluate: rebuilds from Bill Claff's Optical
  Bench (photonstophotos.net), not ours to redistribute.

## Credits and licence

Code and network: MIT. Example designs: CC BY 4.0. Glass data: SCHOTT optical glass catalogue. Patent
examples in the GUI library are from published patent documents, each with its number. Much of the code
was written with AI coding assistants; the problem choices and the physics are the author's.

## Checksums

    SHA-256  seqgen17_102M.pt  1a568dcf54dc62ce99d9911ca9eca14b63897acf25fde909914932e81e876962
