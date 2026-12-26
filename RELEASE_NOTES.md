# v0.12.0: network 19 and the contrast hammer

This release adds network 19, a new network that proposes spherical camera lenses with 4 to 14 elements from 14 to
400 mm, and the contrast hammer, a small C program that keeps improving a lens that already passes. The code stays
MIT; the network 19 weights are for research and other non-commercial use (CC BY-NC 4.0).

## After v0.12.0

- 2026-12-26, 14-21 mm pass rate corrected in this note, `README.md` and `docs/MODEL_CARD.md`: about 6 good per
  100 by a wavefront calculation, not 12.7 (see the note under the test results). Nothing else changed.
- 2026-12-25, `examples/net19/` refreshed: clear apertures sized for the beams the rules judge (the first files cut
  the corner beam of the 18 mm), pictures and a new `contrast.csv` from a wave calculation, sections drawn with each
  surface ground to its own clear aperture (flat beyond, no sharp rims), the 400 mm f/4 replaced by one that passes
  the wave calculation too, and the 28 mm's iris moved 0.001 mm back (at the four decimals of the first file the
  package read it as invalid). The GUI's Zemax and CODE V export now lists 12 fields packed towards the corner (the
  most that OpticStudio's student edition reads), sets the vignetting factors to the rules' beams (wider towards the
  corner from 100 mm up), turns ray aiming on beyond 20 degrees half field, and writes clear apertures as fixed only
  when the prescription gives them. The package and its rules are unchanged.

## What's new

- **Network 19** `seqgen19_104M.pt` (418 MB, CC BY-NC 4.0): a diffusion model with a transformer denoiser, 104.4
  million parameters, trained on a new bank of 619k distinct good lenses. Compared with v0.11.0's network it covers
  14 to 400 mm (was 21 to 135 mm), keeps cemented groups buildable (no group of 4 or more, at most one triplet), and
  can be asked for a total length and for four colour limits. On held-out layouts, 29.2 of 100 starts end good under
  its rules, against 23.2 for the previous (unreleased) network; at 150 to 400 mm 27.9 against 8.7.
- **The pipeline runs each network by its own test** (`lens/pipeline.py`, `PROCEDURES`): network 19 pre-optimises
  (the real-ray blur stage up to 36.5 mm), checks, and polishes only the starts that do not pass yet, under the lj19
  rules with the sound-form check; layouts are drawn from the buildable ones. The lookjob17 network keeps its v0.11.0
  procedure.
- **Contrast hammer** (`lens/hammer.c`, `lens/hammer.py`, `python -m lens hammer`): knocks a lens (nudges every number
  or swaps a glass), re-optimises, and keeps the change when the mean contrast over the picture rose and every rule
  still holds. Layout and element count never change. Example: a 28 mm f/4 good lens of network 19 went from a mean
  contrast of 58.2 to 69.3 in 10 seconds of one CPU core and still passes the package's check. Every result is judged
  again by the package; when the hammer's last lens fails that check, the best earlier one that passes is taken.
  Needs a C compiler (Linux, macOS; Windows through WSL).
- **Hammer as the finisher** (`python -m lens design ... --finisher hammer`): in place of the polish, for network 19.
  In a test on 1,038 drafts at 50 to 135 mm (older chart rules), one draft per request ended good 67 times in 100
  with the hammer against 56 with the polish (f/2.8: 76 against 63; f/4: 81 against 70); at f/2 there was no gain (42
  against 45); 28 to 35 mm were not tested. The polish stays the default.
- **`api.check(..., sound=True)`** and `python -m lens check --sound`: network 19's verdict (bar `lj19bfadi` plus the
  sound-form check). Every report now includes the sound form and the thickness index.
- **GUI**: loads network 19 (`seqgen19_104M.pt` next to the GUI, or `--net`), finishes its proposals by its own
  procedure, and shows the lj19 verdict in the package check.
- **Example designs** from network 19's held-out test (`examples/net19/`): 12 lenses from 18 to 400 mm, among them a
  24 mm f/1.8, a 90 mm f/1.8 with 6 elements and a 300 mm f/4 with 5, each as JSON, .zmx and a picture with its field
  MTF, CC BY 4.0.

## Test results

Held-out test of network 19: 17,472 starts on layouts it was not trained on, 14 to 400 mm, f/1.4 to f/8. Good per 100
starts, rules `lj19bfadi` with the sound-form check:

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

Both with the default ask (a good lens with every aberration number at 0, from 6 elements up). With the plain good
ask network 19 scores 27.3. On CPU, the released pipeline took 120 starts at ten requests from 28 to 135 mm (5 to 10
elements) to 45 good lenses, a median of 42 seconds a start on one core.

## Training

Trained from scratch on 8 NVIDIA B200 GPUs for about 80 minutes, 1.5 billion rows, on a bank found by this project's
own search: 619k distinct good lenses, 229k hindsight rows, 9.56M pre-optimised designs, 714k random valid designs,
and 8,451 variants of 53 published spherical camera-lens patents (each shifted and re-polished; about 0.13% of each
training batch). No real-lens prescriptions are in the training data as such. A near-copy check at the spec and
layout of 238 real and 98 patent lenses found no network 19 proposal or finished lens within 0.10 of any of them in
the bank's shape units (near-copy line 0.03; closest 0.11). See `docs/MODEL_CARD.md`.

## Known limits

- **Fast wide angles** remain rare: 13 good of 1,152 test starts at 24 to 28 mm and f/2 or faster.
- **Fast normals**: about 4 good per 100 starts at 45 to 60 mm and f/2 or faster.
- **Ultra-wide** (14 to 21 mm) passes at about a fifth of the rate of 21 to 135 mm once contrast is computed from
  the wavefront: about 6 against roughly 30 good per 100 (see the note under the test results).
- **Colour**: about one good lens in ten meets all four colour limits unasked (12% when asked).
- **Patents**: some training variants come from patents that may still be in force; check a design before building
  or selling it.
- **Surfaces crossing at the rim**: the rules check air gaps on the axis; run `api.air_gaps` before building.
- The hammer's gain sits in the outer picture; the centre at 40 lp/mm can drop a little, and glass weight, price and
  distortion tend to run up to their limits.
- Spherical surfaces only. Designs are not toleranced. The MTF is geometric with a diffraction factor.

## Install and first design

    git clone https://github.com/natsuiroazusa/generative_optical_design
    cd generative_optical_design
    python -m venv .venv && . .venv/bin/activate
    pip install torch             # CUDA build on a GPU machine
    pip install -e ".[test]"
    curl -LO https://github.com/natsuiroazusa/generative_optical_design/releases/download/v0.12.0/seqgen19_104M.pt
    python -m lens design --f 85 --fno 2.8 --elements 7 --network seqgen19_104M.pt --n 32 --out designs/
    python -m lens hammer designs/candidate_1.json --seconds 10
    python gui/server.py --net seqgen19_104M.pt

## Licences

- Code (including the hammer): MIT (`LICENSE`).
- Network 19 weights `seqgen19_104M.pt`: CC BY-NC 4.0 (`LICENSE-WEIGHTS`). For commercial use, ask through the
  repository's issues.
- The lookjob17 network of v0.11.0 stays MIT.
- Example designs: CC BY 4.0. Publishing a design makes it prior art.

## Not included

- The training bank and the code that builds it.
- The real lenses used to calibrate the rules and to evaluate: rebuilds from Bill Claff's Optical Bench
  (photonstophotos.net), not ours to redistribute.

## Files

    SHA-256  seqgen19_104M.pt  0aec1c76501a09f0cb4fbcec4730a9e2744328dd213827cd61e259adb4bf3af9
