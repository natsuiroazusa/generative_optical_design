# Model cards

Two networks run with this package. Network 19 (`seqgen19_104M.pt`, v0.12.0) is the current one; the lookjob17 network
(`seqgen17_102M.pt`, v0.11.0) keeps working with the same code. `lens.pipeline` tells them apart from the checkpoint and
runs each by the procedure of its own test (`pipeline.PROCEDURES`).

# Network 19: seqgen19_104M

## Model

- **What it is**: a diffusion model with a transformer denoiser (`lens.seqgen15.Denoiser15`) that proposes spherical
  camera lenses with 4 to 14 elements, 14 to 400 mm focal length, for a full-frame image. A lens is a sequence of
  tokens, one per element (curvatures, centre thickness, air space after it, cemented or not, glass nd, vd and partial
  dispersion) and one for the aperture stop.
- **Size**: 104,435,079 parameters; width 1024, 8 layers, 16 heads, additive conditioning, token rows up to 16
  elements plus the stop. EMA weights, float32, 418 MB.
- **Inputs**: the spec (focal length, f-number, half field, back-focus range, element count), the layout (which
  elements are cemented, where the stop is), and the quality asked for: levels under the rule sets lj16 and lj16r and
  45 quality numbers (MTF figures, colour, distortion, the aberration profile, total length, and four colour limits:
  spherochromatism, secondary axial colour, violet focus and colour at the centre). Parts of a lens can be given and kept.
- **Outputs**: the numbers of every token, a polish-success logit, the predicted quality numbers, which element can be
  removed, and predicted spot-diagram numbers.
- **File**: `seqgen19_104M.pt` holds tensors only (EMA weights, config, rule-set names, normalisation, step) and loads
  with `torch.load(..., weights_only=True)`; `lens.pipeline.load` returns the network ready to sample.
- **Licence**: CC BY-NC 4.0 (`LICENSE-WEIGHTS`): research and other non-commercial use. The code is MIT.

## Intended use

Proposing starting points for lens design at a given spec, inside a pipeline that pre-optimises, polishes (or
hammers) and checks every proposal with a ray tracer (`lens/pipeline.py`, `python -m lens design`, the GUI). Raw
proposals rarely pass on their own; the finishing step is part of the method. The output is a design to analyse
further in an optical design program, not a finished, toleranced or manufactured lens.

## Training data

A bank of lenses found by this project's own search, judged under the project's rules (bar lj19: the lj18 build
rules plus a thickness limit per element, a length limit by focal length and a higher 40 lp/mm floor for long lenses).
Only layouts that meet the cemented-group rule (no group of 4 or more elements, at most one triplet) get new starts.

| Tier | Rows | What |
|------|------|------|
| G | 619,144 | distinct good lenses, 4 to 14 elements, 14 to 400 mm, back focus at least 20 mm |
| H | 228,884 | hindsight rows: good lenses filed at a slower f-number |
| P | 9,562,594 | pre-optimised designs, with their measured quality |
| R | 713,978 | random valid designs |
| PV | 8,451 | variants of 53 published spherical camera-lens patent designs (25 patent families) |

Held out from training: whole spec cells (S-cell), whole layouts (S-layout), whole lineages (S-lineage) and six
patent families.

**Patent variants (PV).** Each variant started from a published patent example, shifted by 1 to 5% and re-polished
until it passed the rules; the polish moves them well away from the patent (median distance to the parent 0.36 in the
bank's shape units, where 0.03 counts as a near-copy). They are about 1.4% of the good rows and were capped at about
0.13% of each training batch. The patents are dated 1977 to 2023; some may still be in force. Before building
or selling any design, check it against the patents in force where you are.

**Lineage.** No real-lens prescription is in the training data as such. The bank grew from the earlier banks, which
include 166 good lenses (0.03% then) from a search that started partly from variants of real lenses (see the
lookjob17 card below).

**Near-copy check.** At the spec and layout of each of the 238 real spherical lenses used to calibrate the rules
(Optical Bench rebuilds, not distributed), network 19 made 4 raw proposals, and the one closest to the real lens was
finished by the released pipeline: 952 proposals and 238 finished lenses (92 of them good). The same for the 98
spherical patent examples behind the patent variants: 392 proposals and 98 finished lenses. Distance is the rms of the
bank's shape numbers (element powers, bendings and spacings in focal lengths), where the bank counts anything within
0.03 as a near-copy. The closest network lens to any real lens of the same layout is 0.11 away, to any patent example
0.17; none is within 0.10. For scale, 16 of the real lenses have another real lens of the same layout within 0.03 (32
within 0.10), and 10 patent examples have another within 0.03. The network does not reproduce the real or patent
lenses it was checked against.

## Training

From scratch on 8 NVIDIA B200 GPUs: 22,888 steps of 65,536 rows (1.5 billion rows), about 80 minutes, final EMA
weights, no early stopping. Mixed tasks: plain generation and infilling (glass, spans, groups, curvatures, spacings),
element-removal and repair pairs, and the spot-diagram outputs.

## Evaluation

The held-out test: 17,472 starts on held-out layouts (three per element count, 4 to 14) over the spec grid (14 to 400
mm, f/1.4 to f/8, full frame). A start is one proposal taken through the procedure of `lens.pipeline` for this
network: pre-optimisation (the real-ray blur stage up to 36.5 mm), the check with 1,024 rays per field under `lj19bfadi`
with the sound-form check, and, for starts that do not pass yet, 30 polish steps under `lj19befadi` and the check
again. Good per 100 starts:

| Held-out test                          | Network 19, plain ask | Network 19, default ask | Previous network (round 18, not released), default ask |
|----------------------------------------|-----------------------|-------------------------|-------------------------------------------|
| All                                    | 27.3                  | 29.2                    | 23.2                                      |
| 21-135 mm                              | 28.3                  | 30.4                    | 25.0                                      |
| 14-21 mm (see the note below)          | 13.9                  | 12.7                    | 10.4                                      |
| 150-400 mm                             | 24.6                  | 27.9                    | 8.7                                       |
| Unseen spec cells                      | 25.8                  | 27.2                    | 24.5                                      |
| 24-28 mm at f/2 or faster (of 1,152)   | 12 good               | 13 good                 | 13 good                                   |
| 14 and 16 mm, never trained (of 320)   | 6 good                | 4 good                  | 3 good                                    |
| Valid starts                           | 44.6%                 | 42.6%                   | 38.3%                                     |

**14-21 mm, corrected 2026-12-26.** The rules compute contrast as the geometric MTF times the diffraction limit of
the picture centre. At the edge of very wide lenses the beam is much narrower than at the centre, and there that
formula overrates contrast. With the MTF computed from the wavefront on the same beams, 68 of network 19's 130 good
14-21 mm lenses fall below a floor (almost all in the corner, tangential, at 30 or 40 lp/mm), so network 19's
14-21 mm figure is about 6 good per 100, not 12.7. The same check fails 15% of a sample of 234 good 24-35 mm lenses
and 3% of 90 at 40-135 mm. The rules in this release are unchanged; the example designs pass the wave calculation as
well (`examples/net19/README.md`).

The default ask (`seqgen15.default_want`) is the good ask plus all 16 aberration numbers at 0 from 6 elements up.
Good per 100 by element count, default ask: 4: 9.3, 5: 17.5, 6: 25.2, 7: 30.5, 8: 34.2, 9: 35.8, 10: 35.3, 11: 34.9,
12: 28.8, 13: 33.2, 14: 30.2 (the package keeps the plain ask at 4 and 5 elements). Asking for the four colour limits
as well: 29.4 good per 100, and 12.0% of the good lenses meet every colour limit, against 9.9% with the default ask.

Of the good lenses with the default ask: 1.9 cemented groups per lens, 46% with a three-element group, none with four;
11% of cemented joints join two elements of the same sign of power. In simulated builds with random manufacturing errors,
the mean share of builds that stay good is 94%.

Memorisation probe of that test: the median distance from the network's good lenses to the nearest training lens of
the same layout is 0.74, against 0.49 for held-out good lenses of the bank: the network's lenses are further from the
training lenses than the bank's own unseen lenses are.

**Check of the released code.** The public pipeline (`lens/pipeline.py`, procedure `net19`) was run on CPU for this
release: 120 starts at ten requests from 28 mm f/4 to 135 mm f/4 (28/4, 35/2.8, 35/5.6, 50/2, 50/2.8, 60/4, 85/2,
85/2.8, 105/2.8, 135/4), 5 to 10 elements, two random buildable layouts per request and element count, back focus at
least 20 mm. 45 ended good under `lj19bfadi` with the sound-form check (37.5 per 100, standard error 4.4); 50/2 gave 0
of 12 and 85/2 1 of 12, 35/5.6 11 of 12. Median 42 s per start on one CPU core. This shows that the released code runs
the procedure; it is not a second test, since its requests and layouts differ from the held-out test's.

## Limits

- **Fast wide angles** remain rare: 13 good of 1,152 test starts at 24 to 28 mm and f/2 or faster.
- **Fast normals**: about 4 good per 100 starts at 45 to 60 mm and f/2 or faster.
- **Ultra-wide** (14 to 21 mm) passes at about a fifth of the rate of 21 to 135 mm once contrast is computed from
  the wavefront: about 6 against roughly 30 good per 100 (see the note under the test results).
- **Colour**: about one good lens in ten meets all four colour limits unasked.
- **Surfaces crossing at the rim**: the rules check air gaps on the axis; run `lens.api.air_gaps` before building.
- Spherical surfaces only; the glass palette is a curated SCHOTT subset with relative prices; the MTF is geometric
  with a diffraction factor; designs are not toleranced.

# Network lookjob17: seqgen17_102M (v0.11.0)

### Model

- **What it is**: a diffusion model with a transformer denoiser (`lens.seqgen15.Denoiser15`) that proposes spherical
  camera lenses with 4 to 14 elements. A lens is a sequence of tokens, one per element (curvatures, centre thickness,
  air space after it, cemented or not, glass nd, vd and partial dispersion) and one for the aperture stop.
- **Size**: 102,446,002 parameters; width 1024, 8 layers, 16 heads, additive conditioning, token rows up to 16
  elements plus the stop. EMA weights, float32, 410 MB.
- **Inputs**: the spec (focal length, f-number, half field, back-focus range, element count), the layout (which
  elements are cemented, where the stop is), and the quality asked for: levels under the rule sets lj16 and lj16r and
  40 quality numbers (MTF figures, colour, distortion, aberration profile). Parts of a lens can be given and kept.
- **Outputs**: the numbers of every token, a polish-success logit, the predicted quality numbers, and which element
  can be removed.
- **File**: `seqgen17_102M.pt` holds tensors only (EMA weights, config, rule-set names, normalisation) and loads with
  `torch.load(..., weights_only=True)`; `lens.pipeline.load` returns the network ready to sample.

### Intended use

Proposing starting points for lens design at a given spec, inside a pipeline that pre-optimises, polishes and checks
every proposal with a ray tracer (`lens/pipeline.py`, `python -m lens design`, the GUI). Raw proposals are rarely good
on their own; the polish is part of the method. The output is a design to analyse further in an optical design
program, not a finished, toleranced or manufactured lens.

### Training data

A bank of lenses found by this project's own search (random starts, pre-optimisation, polish and structure moves over
earlier rounds), judged under the project's rules:

| Tier | Rows | What |
|------|------|------|
| G | 610,729 | distinct good lenses (pass the rules), up to 14 elements, back focus at least 20 mm |
| H | 622,725 | hindsight rows: good lenses filed at a slower f-number |
| P | 8,583,067 | pre-optimised designs, with their measured quality |
| R | 1,015,632 | random valid designs |
| removal pairs | 507k | a lens and the same lens with one element removed and re-polished |

Held out from training: whole spec cells (S-cell), whole layouts (S-layout) and whole lineages (S-lineage).

**Lineage.** No real-lens prescription is in the training data as such. 166 of the good lenses (0.03%) come from an
earlier round whose search started partly from variants of real lenses, and 8 of them are near-copies of a real lens
(normalised token distance under 0.05, the bank's own duplicate radius, after scaling both to the same focal length).
A check against 238 real lenses found that the network does not reproduce them: 176 proposals at those lenses' own
specs and layouts, raw and after the polish, stayed at 0.52 or more from the real lens, and none of the released
example designs is within 0.45 of any real lens. Raw proposals at 40 training lenses' own specs stayed at 0.20 or more
from those lenses (median 0.83): the network does not copy its training lenses either.

### Training

From scratch on 8 NVIDIA B200 GPUs: 45,776 steps of 65,536 rows (3.0 billion rows), 208 minutes, final EMA weights,
no early stopping. Mixed tasks: plain generation and infilling (glass, spans, groups, curvatures, spacings).

### Evaluation

The held-out test: on held-out layouts, every spec cell of the grid (21-135 mm, f/1.4-f/8, full frame), 2 starts each;
a start is one proposal taken through pre-optimisation, a screen, a 30-step polish and the check with 1,024 rays per
field under the default rules (`lj17fadi`).

| Held-out test                      | This network | Previous network (lookjob16, not released) |
|------------------------------------|--------------|---------------------------------------------|
| Good per start, 4-10 elements      | 0.222        | 0.190                                       |
| Good per start, 11-14 elements     | 0.216-0.260  | not trained on 11-14                        |
| Good per start, unseen spec cells  | 0.31         | 0.23                                        |
| Valid starts                       | 60%          | 56%                                         |
| Good, 24-28 mm at f/2 or faster   | 0 of 1,152   | 0 of 720                                    |

**Default ask.** The released code asks for a good lens with all 16 aberration numbers at 0 from 6 elements up
(`lens/seqgen15.py`, `default_want`; `LJ_ASK_AB0=0` turns it off). Two tests of this network on held-out layouts, same
pipeline, no retraining: a paired test of 7,680 starts per arm at 4 to 14 elements, 0.234 good per start with the
plain ask against 0.286; and a test at 4 to 10 elements, 0.221 (9,600 starts) against 0.288 (12,480 starts). Four
elements did worse in both (0.110 against 0.094 in the second), five elements in the second (0.185 against 0.166),
so 4 and 5 elements keep the plain ask. Fast wides stayed near zero with either ask.

Memorisation probe of that test: the median distance from the network's good lenses to the nearest training lens is
0.776, against 0.822 for held-out good lenses of the bank.

### Limits

- **Fast wide angles**: none of 1,152 test starts at 24 to 28 mm and f/2 or faster ended as a good design.
- **Colour in fast lenses**: secondary axial colour stays high at f/2 and faster; anomalous-dispersion glass is not
  placed deliberately.
- **Cemented pairs**: 3.0 per lens on average; 30% join two elements of the same sign of power.
- **Surfaces crossing at the rim**: in 2.4% of good designs, two surfaces across an air gap cross slightly near the
  rim. The rules check air gaps on the axis only; run `lens.api.air_gaps` before building.
- **Fewer fast designs near 50 mm** pass than at longer focal lengths: the rules ask the same MTF at every focal
  length, and a 50 mm lens covers a wider field than a 90 mm one.
- **Total length** is not controlled.
- Spherical surfaces only; the glass palette is a curated SCHOTT subset with relative prices; the MTF is geometric with
  a diffraction factor; designs are not toleranced.

### Licence

MIT, as the code. The example designs in `examples/lookjob17/` are CC BY 4.0. Publishing a design makes it prior art.
