# Lens design GUI

A local web app for designing a lens with exact optics on the CPU, with the trained network plugged in for proposals.
It needs numpy (and torch for the package's bar check, the aimed edit search and the network); it serves only to
this computer (`127.0.0.1`), nothing goes out.

Four pages (**Design, Aberrations, Near focus, Bokeh**), the **lj17 rules** in every number, **vignetting** through the
lens's own apertures, the axis spot with **central symmetry**, a **Generate** page for network proposals (judged as they
come out and after the search's own finish), the **aimed edit search** as the default Explore engine, **Export…** to
Zemax .zmx, CODE V .seq or a plain table, .zmx import, a **Methods** page (how every number is computed and what is not
modelled) and per-lens **notes** (gui/notes/notes.json, with a Markdown view).

![main view](docs/1_main.png)

## Start it

macOS or Linux: double-click **`Start Lens GUI.command`** in this folder (macOS, first time: right-click > Open, because
it is a script from outside the App Store), or in a terminal from the repository:

    bash gui/start.sh

The first run makes `gui/.venv` and installs numpy and torch (needs the internet once; torch is about 200 MB, a minute or
two). Then the browser opens at http://127.0.0.1:8765. Close the terminal window or press Ctrl-C to stop.

Options: `--port 8766`, `--no-torch` (skip torch: exact search and the built-in lj17 numbers still work),
`--net path/to/seqgen19_104M.pt` (the network), `--no-browser`. A network file named `seqgen19_104M.pt` (network 19,
v0.12.0) or `seqgen17_102M.pt` (lookjob17, v0.11.0) in this folder or in `~/Downloads` is picked up by itself; with
both, network 19 is used.

Windows: double-click **`start.bat`** in this folder (or run `gui\start.bat` in a terminal; same options). It uses, in
order, the Python in `LENS_PY`, `gui\.venv`, or a `venv` folder two levels up; with none of them it makes `gui\.venv`
and installs numpy and torch (the CUDA build when an NVIDIA driver is there). The network runs on the GPU when CUDA
works (`set LENS_NET_DEVICE=cpu` keeps it on the CPU); the bar check, aimed moves and the search finish stay on the CPU
(lens.editsearch is CPU-only, and one lens at a time is faster there). An older copy still running on the port is
stopped with its worker processes. Close the window to stop.

## What is on the screen

| panel | what it does |
|---|---|
| **Lens** | section with real meridional rays (axis, 0.7 field, corner, through the bar's vignetted pupils). Click an element: split, remove, add an element after it, cement / un-cement, change its glass. Elements outside real-lens form are outlined red. |
| **Field MTF** | contrast vs image height (the project's standing rule), 10 / 20 / 40 lp/mm full-frame equivalent, tangential solid, sagittal dashed, d/F/C 2:1:1 at the best axial focus. Grey = the lens before the last change. |
| **Spots** | five fields, d/F/C rays, and the two curves per spot: the visible shape (spot rendered with a 3 µm kernel, contour at 25% of the peak) and the boundary (99% of the light per direction). The dotted line is the symmetry line (fixed by physics). **Drag any handle on a curve** (hover to see them): the lens bends to follow. |
| **Let the design move** | *Polish* (same layout and glass). The **freedom τ** knob + *Explore*: small τ re-bends, middle τ tries one structure move (split, remove, add, cement, un-cement, glass swap), large τ composes two moves plus bigger re-bends. Every candidate is polished and ranked; click one to take it (Undo goes back). |
| **Quality and soundness** | the **lj17 verdict** (good / look / fails, and every rule it misses), MTF headroom on the lj17 fields (axis, 0.7, 0.9, corner; corner sagittal floor eased in fast-wide cells; 20 lp/mm alone >= 0.08 at 0.9 field and corner), colour, distortion, corner illumination, mass, cost; and the sound-form flags against real lenses (thickness / diameter, bending, total power, rim slope for wides, lj17 glass floors, glass depth, shape factor, thickest element, air, iris room, mass vs real lenses of the spec). *Bar check* runs the package's own judge (lj17 / lj17r and lj16 for reference, 1,024 rays; needs torch). |
| **Aberrations by element** | third-order contributions per element in µm at the image, rows in priority order (spherical, axial colour, coma, astigmatism, lateral colour, distortion; Petzval last). Large opposite-sign cells are the designed balances. |
| **Prescription** | every radius, thickness, glass and air space is editable. |

### The other pages

![aberrations](docs/6_aberrations.png)

![near focus](docs/7_near_focus.jpg)

![bokeh](docs/8_bokeh.png)

- **Aberrations**, in priority order: spherical (longitudinal, one curve per colour d / F / C / g, so the
  spherochromatism shows), axial colour (paraxial focus vs wavelength 430-680 nm: the secondary spectrum), coma (ray
  fans at the axis, 0.7 field and corner, tangential and sagittal), astigmatism and field curvature (tangential and
  sagittal focus vs image height), lateral colour (F, C, g minus d vs image height), distortion, **vignetting**
  (illumination vs image height in EV through the lens's own apertures, the pupil left after mechanical vignetting,
  cos⁴ alone, the bar's assumed pupil, and the pupil footprints), third-order sums.
- **Near focus**: through-focus MTF (axis, 0.7 field, corner; t and s; 10 / 20 / 40 lp/mm), field MTF at any sensor
  position (contrast vs image height, slider), and point images over 5 fields x 7 sensor positions (± 2 depths of focus).
- **Bokeh**: out-of-focus points through the lens's own apertures (cat's eyes from real vignetting), background and
  foreground, centre to corner, at a chosen disc size; the disc's brightness profile (bright rim = busy, soft edge =
  smooth) and its numbers. The lens is at infinity focus with the sensor moved (close-focus changes are not modelled).

Vignetting note: the clear apertures are the ones the bar sizes for its assumed pupils (0.75 of the pupil height at 0.7
field, 0.45 x 0.8 at the corner), so the vignetting shown is the vignetting the bar allowed that design.

**Change f-number** opens a lens up (or stops it down) in eighth-stop steps with a polish at each; *New from a
spec* uses it when the closest library lens is slower than asked. Polished lenses are near their optimum, so opening
more than about half a stop usually needs a structure change too (Explore at a higher τ).

**Engines for Explore:** *Aimed moves* is the default when torch is installed; *Exact search* (gui/solve.py: split, remove, cement, un-cement, glass swap, add, re-bend,
mixed by τ); *Aimed moves* (lens/editsearch.py, when torch is installed: moves aimed at where the
third-order load sits and at elements that break the form limits); *Network* (the trained network). All three hand
their proposals to the same exact polish and ranking.

**Open lens…** has the library (283 sound lookjob14 good lenses, the best few per focal length x f-number cell, and
the package examples) and **New from a spec** (focal length, f-number, elements, layout): it starts from the
closest library lens that is as fast or faster, scaled; with the network connected, from a network proposal.

## The drag

- Same glasses and element count; rim sag of every surface, air spaces and focus move; focal length held by rescaling.
- Levenberg steps of at most 30 µm (the linear model holds to about 0.03 mm, halved down to ~1 µm when the real rays disagree), Jacobian re-taken each step in parallel over the CPU cores (about 0.4 s a step on 4 cores).
- The axis spot has central symmetry: its two curves are circles (the 25%-of-peak contour of the
  rotationally averaged spot and the 99% radius) and a drag resizes the whole circle.
- The dragged point and its neighbours along the curve get the target; with *neighbouring fields follow* on, nearby
  fields get the same relative change, fading over 0.15 of the field.
- Everything else is held softly (curves 3 µm / 10 µm, handles by priority order). *Hold steady* boxes make a
  hold 10x stiffer; the *others hold* slider scales every hold (0.3x to 3x). Defaults: axial colour and distortion held, spherical free.
- Construction floors are hard (a floor that is already broken may not get worse). Budget: 0.2 mm sag or air per
  surface, 0.1 mm refocus. The message says how much of the drag was reached and what stopped it. A stiff polished
  lens reaches roughly 10-20% of curve change per drag; for more, raise τ and Explore.

## The polish

Levenberg-Marquardt on the bar's own MTF figure (30% 10 + 50% 20 + 20% 40 lp/mm) at six fields (0, 0.35, 0.5, 0.7,
0.9, 1), in units of the lj17 good floor interpolated over the field (t and s apart), so a dip between the bar's fields
counts, plus the 20 lp/mm floor at 0.9 field and corner; stiff barriers at the real-lens floors (lj17 centre and edge
floors, diameter / centre <= 35, air >= 0, iris room, thickness / diameter <= the real 95th percentile, glass depth and
shape factor (lj17), rim slope for wides, steepness 0.85, back focus); distortion held; axial and lateral colour
may not get worse. Variables: curvatures, air spaces, glass thicknesses, focus. 192 rays per wavelength (fewer let the
polish tune to the estimator's noise).

## The network plug-in (gui/model_plugin.py)

With torch and a network (`--net`, or `seqgen19_104M.pt` / `seqgen17_102M.pt` next to the GUI):
- **Generate** proposes lenses for a spec with 4 to 14 elements: the layout typed, the commonest library layouts for an
  element count, or, with no element count, one layout per count tried first and the budget then spent on the best.
  Each proposal is judged raw and after the search's own finish (lens.pipeline.finish with the network's procedure:
  network 19 pre-optimises, with the real-ray blur stage up to 36.5 mm, and polishes under lj19befadi the proposals
  that do not pass yet; lookjob17 pre-optimises and polishes every proposal under lj17fa, 30 steps). Check with the
  package also reports lj19 (network 19's verdict: lj19bfadi with the sound-form check).
- In Explore, the **Network** engine: τ < 0.35 re-noises the whole lens to t0 = 0.15 + 0.6 τ and denoises (same
  structure); τ >= 0.35 makes a structure move (split / remove / add / cement / uncement), infills the touched tokens
  (and their neighbours when τ > 0.7) and gives the rest soft-known at t = 0.5 (τ - 0.35). Every proposal then goes
  through the same exact polish and ranking.
Older checkpoints of the project (4-10 elements) still load and are listed by round.

## Accuracy

`python3 gui/tools/selftest.py` compares the GUI's numpy optics with the package's judge (lens.api.check, 1,024 rays):
on 10 library lenses the six MTF figures agree to 7e-6 (lj17: all eight figures and the 20 lp/mm values agree to 1e-4,
and the verdict matches on 14 lenses: `gui/bar17.py`) (prescriptions are stored to 4 decimals), and distortion and
colour agree exactly. Clear apertures use the same rays as lens.model's rules.

## Files

`optics.py` (tracing and analyses), `bar17.py` (the lj17 bar in numpy), `views.py` (aberrations, near focus, bokeh,
vignetting), `solve.py` (polish, spot curves, drag, moves, τ search), `library.py` (tokens to
prescriptions, samples), `model_plugin.py` (network and package judge), `server.py` (local HTTP server),
`static/` (page), `samples/` (library), `tools/build_library.py` (curate a found*.npz), `tools/selftest.py`.
