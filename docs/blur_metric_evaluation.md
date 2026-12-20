# Blur check evaluation

Measured 20 December 2026. Code: `edge_width()` in
[processing/quality_gate.py](../processing/quality_gate.py).

**Result:** the input quality gate now judges blur by **edge width**. Above **1.10** it gives a
warning, above **2.0** it rejects the bracket. It replaces the variance of the Laplacian, which
no threshold could make work on our photos.

## Why the old check was replaced

The old score was the variance of the Laplacian in the sharpest tile, after a brightness gain
(warn below 60, reject below 20). It measures contrast as much as sharpness:

- House 1 bracket 9 scored 55864 sharp and still 2237 after medium blur, so medium blur passed.
- Uni bracket 1 scored only 231 although unblurred.

Sharp photos scored 231 to 55864 and medium-blurred ones 23 to 2237. The ranges overlap, so a
different threshold would not have helped.

## Method

**Photos.** The 17 real brackets from a Pixel 8: 12 from the shoot "house 1" and 5 from "uni".
Only the middle exposure of each bracket was scored.

**Blur.** Added to the full-size picture (4032 × 2268 px) before any downscaling:

| Name | What was applied |
|---|---|
| light | Gaussian, sigma 2 px |
| medium | Gaussian, sigma 5 px |
| heavy | Gaussian, sigma 10 px |
| motion | horizontal streak, 15 px |

**Scoring.** All scores use the same grey copy, 1024 px on the long side, cut into 4 × 4 tiles.
The sharpest tile gives the photo's score, so a mostly plain wall can still pass. Both
candidates go up with blur, and take the worse of the horizontal and vertical direction in each
tile so that motion blur counts.

- **Candidate a, re-blur** (Crété-Roffet et al. 2007, "The blur effect"): blur the picture again
  with a 9 px averaging filter and measure the share of neighbour-pixel difference that
  survives. 0 is sharp, 1 is fully blurred. Not chosen, and removed from the code.
- **Candidate b, edge width** (chosen): at each clear edge, divide the brightness step (within
  8 px on each side) by the steepest slope and by √(2π). For an edge blurred by a Gaussian this
  gives the Gaussian's sigma, in pixels of the 1024 px copy. Contrast cancels out. A tile's
  score is the median over its edges, and it needs at least 30 edges in each direction. An edge
  counts if its step is at least 2 grey levels and 10 times the noise.

## Results

### 17 real brackets, unblurred

| Bracket | Blur type | Old score | Candidate a | Candidate b |
|---|---|---|---|---|
| house 1, 1 | none | 9688 | 0.241 | 0.782 |
| house 1, 2 | none | 10445 | 0.271 | 0.839 |
| house 1, 3 | none | 15986 | 0.246 | 0.690 |
| house 1, 4 | none | 689 | 0.308 | 0.794 |
| house 1, 5 | none | 1844 | 0.310 | 0.848 |
| house 1, 6 | none | 327 | 0.281 | 0.891 |
| house 1, 7 | none | 8473 | 0.285 | 0.841 |
| house 1, 8 | none | 1857 | 0.288 | 0.725 |
| house 1, 9 | none | 55864 | 0.268 | 0.791 |
| house 1, 10 | none | 34560 | 0.164 | 0.631 |
| house 1, 11 | none | 1569 | 0.202 | 0.714 |
| house 1, 12 | none | 772 | 0.282 | 0.744 |
| uni, 1 | none | 231 | 0.358 | 1.012 |
| uni, 2 | none | 7258 | 0.261 | 0.716 |
| uni, 3 | none | 3010 | 0.219 | 0.775 |
| uni, 4 | none | 11898 | 0.181 | 0.736 |
| uni, 5 | none | 776 | 0.277 | 0.815 |

### Blurred versions of six brackets

| Bracket | Blur type | Old score | Candidate a | Candidate b |
|---|---|---|---|---|
| house 1, 9 | light | 21423 | 0.293 | 0.980 |
| house 1, 9 | medium | 2237 | 0.426 | 1.442 |
| house 1, 9 | heavy | 72 | 0.691 | 2.513 |
| house 1, 9 | motion | 46337 | 0.352 | 1.534 |
| house 1, 6 | light | 138 | 0.371 | 1.112 |
| house 1, 6 | medium | 23 | 0.552 | 1.749 |
| house 1, 6 | heavy | 4 | 0.769 | 2.952 |
| house 1, 6 | motion | 155 | 0.388 | 1.588 |
| house 1, 10 | light | 11027 | 0.214 | 0.843 |
| house 1, 10 | medium | 747 | 0.343 | 1.376 |
| house 1, 10 | heavy | 48 | 0.597 | 2.529 |
| house 1, 10 | motion | 9837 | 0.309 | 1.205 |
| uni, 1 | light | 159 | 0.411 | 1.250 |
| uni, 1 | medium | 53 | 0.542 | 1.748 |
| uni, 1 | heavy | 8 | 0.754 | 2.698 |
| uni, 1 | motion | 145 | 0.425 | 1.502 |
| uni, 2 | light | 3378 | 0.346 | 0.923 |
| uni, 2 | medium | 593 | 0.531 | 1.505 |
| uni, 2 | heavy | 89 | 0.755 | 2.680 |
| uni, 2 | motion | 6080 | 0.450 | 1.400 |
| uni, 5 | light | 264 | 0.351 | 1.037 |
| uni, 5 | medium | 30 | 0.556 | 1.695 |
| uni, 5 | heavy | 4 | 0.756 | 2.836 |
| uni, 5 | motion | 372 | 0.416 | 1.547 |

### Ranges over all 17 brackets

The other 11 brackets were blurred the same way, to test the thresholds on photos they were not
chosen from. Vertical motion (15 px) was added as an extra case.

| Blur type | Old score | Candidate a | Candidate b |
|---|---|---|---|
| none | 231 to 55864 | 0.164 to 0.358 | 0.631 to 1.012 |
| light | 138 to 21423 | 0.196 to 0.411 | 0.816 to 1.250 |
| medium | 23 to 2237 | 0.325 to 0.565 | 1.295 to 1.809 |
| heavy | 3 to 265 | 0.597 to 0.784 | 2.269 to 2.952 |
| motion | 145 to 46337 | 0.289 to 0.470 | 1.138 to 1.588 |
| vertical motion | 113 to 8609 | 0.279 to 0.517 | 1.079 to 1.610 |

**Candidate a does not separate.** Sharp photos reach 0.358, but motion blur starts at 0.289 and
medium blur at 0.325. **Candidate b does:** there is a gap between the sharpest-looking blurred
photo (1.138) and the softest unblurred one (1.012), except for one case of vertical motion.

### Other cameras

Seven sharp photos not taken with the Pixel 8 (six HDRsoft samples and one CR2) scored 0.61 to
0.82 with candidate b, so none would be flagged.

## Thresholds

| Edge width | Verdict | Effect in the app |
|---|---|---|
| up to 1.10 | OK | processed |
| above 1.10 | Warning | processed, marked on the row |
| above 2.0 | Rejected | skipped |

Applied to the scores above, this gives:

| Blur type | OK | Warning | Rejected |
|---|---|---|---|
| none | 17 | 0 | 0 |
| light | 14 | 3 | 0 |
| medium | 0 | 17 | 0 |
| heavy | 0 | 0 | 17 |
| motion | 0 | 17 | 0 |
| vertical motion | 1 | 16 | 0 |

The finished gate was then run on the same photos. All 17 brackets came out OK, and the blurred
middle frames, saved as full-size TIFFs, gave the same counts except for light blur: 16 OK and 1
warning. RAW files are read at half size and other files at full size, which shifts scores near
the line slightly.

- In a bracket, blur counts **only in the middle exposure**. The dark and bright frames
  scored 0.535 to 1.066 unblurred, but blurred versions of them were never tested.
- If no tile has enough clear edges the width cannot be measured, and the gate gives a
  **warning** that sharpness could not be judged. This did not happen on any photo here.

## Limits

- **All the blur is artificial.** Real camera shake and missed focus have not been tested.
- **The gap is narrow.** Uni bracket 1 scores 1.012 unblurred, and looks slightly soft at 100%.
- **Weak motion can pass.** House 1 bracket 9 with vertical motion scored 1.079.
- **Light blur mostly passes** (14 to 16 of 17).
- **Blur in the dark or bright frame alone is not reported.**
- **Blur in part of the picture is not reported** if another part is sharp, because the sharpest
  tile decides.
- **Few photos:** 17 brackets from one phone, plus seven photos from other cameras.
- **Blur is measured relative to picture size.** The same blur in pixels counts for less in a
  larger photo, because the score is taken on the 1024 px copy.
