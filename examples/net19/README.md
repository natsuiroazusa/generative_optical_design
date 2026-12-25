# Example designs of network 19

Twelve designs from network 19's held-out test (layouts it was not trained on), 18 to 400 mm. Each was proposed by
the network, pre-optimised, polished where it did not pass yet, and checked again here by the package with 1,024 rays
per field under network 19's rules (`lj19bfadi` with the sound-form check). In each spec cell (focal length and
f-number) the pick is the design with the highest MTF figure among the good ones whose neighbouring surfaces stay at
least 0.05 mm apart out to the rim (`lens.api.air_gaps`) and that also pass a wave calculation of the same rules (see
below). "Fastest" means the fastest f-number at that focal length with such a design in the test. They are
stand-outs, not typical output.

Each design comes as

- a JSON prescription (`python -m lens check <file> --bar lj19bfadi --sound`) with the glass indices nd, nF and nC
  of every element and its clear apertures (`clear_semi_diam_mm`, front and back): just large enough for the beams the
  rules judge, which are ellipses on the real stop (and wider towards the corner from 100 mm up);
- a Zemax OpticStudio file (.zmx, sequential), written by the GUI's exporter: 12 fields (the most that OpticStudio's
  student edition reads) at 0, 3, 6, 9, 11 and 13 to 19 nineteenths of the half field, places where OpticStudio's
  MTF-against-field table calculates, packed towards the corner; the judged beams as vignetting factors,
  ray aiming Real for the five lenses wider than 20 degrees half field, the clear apertures above as fixed
  semi-diameters, d, F and C at 2 : 1 : 1, the image plane where the numbers below hold;
- a picture of the lens with its MTF across the field (10, 20 and 40 lp/mm, tangential solid and sagittal dashed,
  against image height) from a wave calculation: the diffraction MTF of the judged beams in d, F and C at
  2 : 1 : 1, at the image plane of the .zmx file. `contrast.csv` holds its numbers at 10, 20, 30 and 40 lp/mm at the
  20 places k/19 of the half field where that table calculates (at the others OpticStudio uses the vignetting factors
  of the nearest listed field). The section beside it draws the judged beams at the axis, 0.7 of the field and the
  corner, and every element as it would be ground: each surface curved to 1.02 times its own clear aperture and flat
  beyond, the glass ending 1 mm further out. Where one surface of an element needs much less glass than the other
  (the steep back of the 18 mm's first element), that leaves a flat instead of a sharp rim.

| File | Focal length | f-number | Elements | Layout | Headroom | Wave | Rim gap (mm) | Picked as |
|------|--------------|----------|----------|--------|----------|------|--------------|-----------|
| 01_18mm_f5.6_14el | 18 mm | f/5.6 | 14 | `A B CD E F G H I \| JK LM N` | 1.79 | 1.69 | 0.10 | widest angle |
| 02_24mm_f1.8_11el | 24 mm | f/1.8 | 11 | `A BC \| D E F GH I J K` | 1.25 | 1.26 | 0.07 | fastest 24 mm |
| 03_28mm_f2_13el | 28 mm | f/2 | 13 | `AB CD E F GH I J K L \| M` | 1.23 | 1.17 | 0.10 | fastest 28 mm |
| 04_35mm_f1.8_14el | 35 mm | f/1.8 | 14 | `AB C D E F \| G H IJ K L M N` | 1.18 | 1.21 | 0.08 | fastest 35 mm |
| 05_45mm_f1.8_11el | 45 mm | f/1.8 | 11 | `A BC \| D E F GH I J K` | 1.24 | 1.21 | 0.10 | fastest 45 mm |
| 06_60mm_f2.8_7el | 60 mm | f/2.8 | 7 | `\| A BC D E FG` | 1.27 | 1.27 | 0.66 | best 60 mm f/2.8 |
| 07_90mm_f1.8_6el | 90 mm | f/1.8 | 6 | `A BCD \| E F` | 1.18 | 1.19 | 0.45 | fastest 90 mm |
| 08_105mm_f1.8_14el | 105 mm | f/1.8 | 14 | `A B CD E F G H I \| JK LM N` | 1.19 | 1.20 | 0.18 | fastest 105 mm |
| 09_135mm_f2.8_12el | 135 mm | f/2.8 | 12 | `A BCD E \| F G HI J KL` | 1.22 | 1.27 | 0.18 | fastest 135 mm |
| 10_200mm_f2.8_7el | 200 mm | f/2.8 | 7 | `\| A BC D E FG` | 1.38 | 1.33 | 7.98 | fastest 200 mm |
| 11_300mm_f4_5el | 300 mm | f/4 | 5 | `A \| B C D E` | 1.33 | 1.23 | 5.03 | best 300 mm f/4 |
| 12_400mm_f4_10el | 400 mm | f/4 | 10 | `A B C DE FG H I \| J` | 1.43 | 1.43 | 0.20 | fastest 400 mm |

Headroom: the lowest MTF figure across the field divided by its good floor, as the package computes it (geometric
MTF times the diffraction limit of the centre of the picture); 1 or more passes. Wave: the same rules (figures and
the 20, 30 and 40 lp/mm floors at the nine fields the rules look at) with the wave calculation, its lowest value
divided by its limit. Rim gap: the smallest air gap between facing surfaces out to the mechanical edge, as
`lens.api.air_gaps` finds it (its own clear apertures, 1 to 1.5 mm of rim). With the files' clear apertures and the
glass as drawn, some gaps come out a little smaller (0.06 mm at the least), and two spots are tight: the ground flats of the 24 mm's last two
elements meet at the rim (0.05 mm apart inside their clear apertures), and in the 300 mm the rim of the element behind
the iris reaches 0.06 mm in front of the iris plane, outside the open iris (there is 5 mm of room to move the iris
forward). Spherical surfaces only; not toleranced.

None of the twelve is close to a published lens: in the shape numbers the training bank uses to drop near-copies
(element powers, bendings and spacings in focal lengths; near-copy radius 0.03), the nearest of 238 real spherical
lenses with the same element count is 0.49 away and the nearest of the 98 spherical patents behind the training
variants 0.75.

**Refreshed after v0.12.0 (2026-12-25).** The first files gave every surface the GUI's clear aperture, which is sized
for the paraxial pupil. For the 18 mm that cut the judged corner beam to 37 % at the stop, so OpticStudio read 0.00 at
40 lp/mm, tangential, in the corner, where the picture showed 0.48. The pictures came from the package's quick
formula, which overrates some corners of very wide lenses; and the files listed four fields, between which
OpticStudio uses the vignetting factors of the nearest one. Now the glass is sized for the judged beams, the files
list 12 fields packed towards the corner, and the pictures come from the wave calculation (the 18 mm reads 0.19
there). The sections now draw each surface only out to its own clear aperture, with a ground flat beyond; the first
ones stretched both surfaces of an element to the larger height, which drew a sharp rim on the 18 mm's first element.
The 400 mm f/4 of
v0.12.0 (14 elements) passed the quick formula but not the wave calculation (40 lp/mm, tangential, at 0.9 of the field: 0.082 against its floor of 0.10, where the quick formula gives 0.131) and was replaced by the next
pick in its cell. The other eleven designs are unchanged, but for one number: in the 28 mm the iris now sits 0.001 mm further back. At
the four decimals of the first file it lay 0.0005 mm inside the vertex of the glass in front of it, and the package read
the file as invalid (the iris closing to f/16 touched the glass by 0.00003 mm).

These designs are licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Publishing a design makes it prior art.
