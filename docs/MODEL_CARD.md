# Model card: seqgen17_102M (lookjob17)

## Model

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

## Intended use

Proposing starting points for lens design at a given spec, inside a pipeline that pre-optimises, polishes and checks
every proposal with a ray tracer (`lens/pipeline.py`, `python -m lens design`, the GUI). Raw proposals are rarely good
on their own; the polish is part of the method. The output is a design to analyse further in an optical design
program, not a finished, toleranced or manufactured lens.

## Training data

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

## Training

From scratch on 8 NVIDIA B200 GPUs: 45,776 steps of 65,536 rows (3.0 billion rows), 208 minutes, final EMA weights,
no early stopping. Mixed tasks: plain generation and infilling (glass, spans, groups, curvatures, spacings).

## Evaluation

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

## Limits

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

## Licence

MIT, as the code. The example designs in `examples/lookjob17/` are CC BY 4.0. Publishing a design makes it prior art.
