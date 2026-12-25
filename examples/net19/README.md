# Example designs of network 19

Twelve designs from network 19's held-out test (layouts it was not trained on), 18 to 400 mm. Each was proposed by
the network, pre-optimised, polished where it did not pass yet, and checked again here by the package with 1,024 rays
per field under network 19's rules (`lj19bfadi` with the sound-form check). In each spec cell (focal length and
f-number) the pick is the design with the highest MTF figure among the good ones whose neighbouring surfaces stay at
least 0.05 mm apart out to the rim (`lens.api.air_gaps`). "Fastest" means the fastest f-number at that focal length
with such a design in the test. They are stand-outs, not typical output.

Each design comes as a JSON prescription (`python -m lens check <file> --bar lj19bfadi --sound`), a Zemax OpticStudio
file (.zmx, sequential; written by the GUI's exporter, not opened in OpticStudio here) and a picture of the lens with
its MTF across the field (10, 20 and 40 lp/mm, tangential solid and sagittal dashed, against image height).

| File | Focal length | f-number | Elements | Layout | Headroom | Rim gap (mm) | Picked as |
|------|--------------|----------|----------|--------|----------|--------------|-----------|
| 01_18mm_f5.6_14el | 18 mm | f/5.6 | 14 | `A B CD E F G H I \| JK LM N` | 1.79 | 0.10 | widest angle |
| 02_24mm_f1.8_11el | 24 mm | f/1.8 | 11 | `A BC \| D E F GH I J K` | 1.25 | 0.07 | fastest 24 mm |
| 03_28mm_f2_13el | 28 mm | f/2 | 13 | `AB CD E F GH I J K L \| M` | 1.23 | 0.10 | fastest 28 mm |
| 04_35mm_f1.8_14el | 35 mm | f/1.8 | 14 | `AB C D E F \| G H IJ K L M N` | 1.18 | 0.08 | fastest 35 mm |
| 05_45mm_f1.8_11el | 45 mm | f/1.8 | 11 | `A BC \| D E F GH I J K` | 1.24 | 0.10 | fastest 45 mm |
| 06_60mm_f2.8_7el | 60 mm | f/2.8 | 7 | `\| A BC D E FG` | 1.27 | 0.66 | best 60 mm f/2.8 |
| 07_90mm_f1.8_6el | 90 mm | f/1.8 | 6 | `A BCD \| E F` | 1.18 | 0.45 | fastest 90 mm |
| 08_105mm_f1.8_14el | 105 mm | f/1.8 | 14 | `A B CD E F G H I \| JK LM N` | 1.19 | 0.18 | fastest 105 mm |
| 09_135mm_f2.8_12el | 135 mm | f/2.8 | 12 | `A BCD E \| F G HI J KL` | 1.22 | 0.18 | fastest 135 mm |
| 10_200mm_f2.8_7el | 200 mm | f/2.8 | 7 | `\| A BC D E FG` | 1.38 | 7.98 | fastest 200 mm |
| 11_300mm_f4_5el | 300 mm | f/4 | 5 | `A \| B C D E` | 1.33 | 5.03 | best 300 mm f/4 |
| 12_400mm_f4_14el | 400 mm | f/4 | 14 | `A B CD E F G H I \| JK LM N` | 1.41 | 3.33 | fastest 400 mm |

Headroom: the lowest MTF figure across the field divided by its good floor; 1 or more passes. Rim gap: the smallest
air gap between facing surfaces out to the mechanical edge. Spherical surfaces only; not toleranced.

None of the twelve is close to a published lens: in the shape numbers the training bank uses to drop near-copies
(element powers, bendings and spacings in focal lengths; near-copy radius 0.03), the nearest of 238 real spherical
lenses with the same element count is 0.49 away and the nearest of the 98 spherical patents behind the training
variants 0.75.

These designs are licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Publishing a design makes it prior art.
