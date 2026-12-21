# Example designs of the lookjob17 network

Ten designs from the network's held-out test (layouts and spec cells it was not trained on), each proposed by the
network, pre-optimised, polished for 30 steps and checked with 1,024 rays per field under the default rules
(`lj17fadi`). They are the stand-outs of that test, picked by the criterion in the last column, not typical output.
Picks 4 and 10 of the same test were left out: two neighbouring surfaces cross near the rim (`lens.api.air_gaps`).

Each design comes as a JSON prescription (`python -m lens check <file>`), a Zemax OpticStudio file (.zmx, sequential;
written by the GUI's exporter, not opened in OpticStudio here) and a picture of the lens with its MTF across the field
(10, 20 and 40 lp/mm, tangential solid and sagittal dashed, against image height).

| File | Focal length | f-number | Elements | Layout | Headroom | Picked as |
|------|--------------|----------|----------|--------|----------|-----------|
| 01_135mm_f1.4_7el | 135 mm | f/1.4 | 7 | `A B C \| DEF G` | 1.32 | fastest overall |
| 02_28mm_f2.8_14el | 28 mm | f/2.8 | 14 | `A B \| C D EF G H I J K LM N` | 1.19 | fastest 28 mm and wider |
| 03_35mm_f2_13el | 35 mm | f/2 | 13 | `A B C D \| E FGHIJ KL M` | 1.14 | fastest 35 mm |
| 05_90mm_f1.4_11el | 90 mm | f/1.4 | 11 | `A B CD \| E FG H I JK` | 1.32 | fastest 75-100 mm |
| 06_50mm_f1.8_11el | 50 mm | f/1.8 | 11 | `A B CD \| E FG H I JK` | 1.19 | fastest 50 mm |
| 07_24mm_f2.8_12el | 24 mm | f/2.8 | 12 | `A B C D E \| FG HI J KL` | 1.18 | widest angle |
| 08_75mm_f2.8_13el | 75 mm | f/2.8 | 13 | `A B C DE F \| G H IJ KL M` | 1.83 | best headroom, f/2.8 or faster |
| 09_135mm_f1.8_5el | 135 mm | f/1.8 | 5 | `A B \| C D E` | 1.21 | fastest with 4-5 elements |
| 11_135mm_f2_14el | 135 mm | f/2 | 14 | `A B \| C D EF G H I J K LM N` | 1.63 | best 14-element (f/2 or faster) |
| 12_90mm_f2_5el | 90 mm | f/2 | 5 | `A B \| C D E` | 1.45 | most compact f/2 (length / f) |

Headroom: the lowest MTF figure across the field divided by its good floor; 1 or more passes. Spherical surfaces only;
not toleranced.

These designs are licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Publishing a design makes it prior art.
