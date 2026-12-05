# Project status

**Last updated:** 5 December 2026 · **Branch:** `fix-real-shoot-problems` (not merged into `main` yet)

## In one paragraph

All nine modules run end to end in the desktop app and in the batch tool. Since the
28 November report, the pipeline was tested on **17 new brackets shot on a Pixel 8**
(one house and the university), which exposed real problems: hand-held brackets did not
line up, some brackets mixed two lenses, and scene detection was unreliable. These are
fixed with general rules (not tuned to these 17 photos), and SceneSense now uses a small
neural network. The work is ready for team review. What is still unproven: results on
more houses, GPS removal (needs ExifTool), and the desktop app hasn't been rerun by hand
since these changes.

## What changed on this branch

| Commit | What it does |
|---|---|
| `fce5ce0` | **Alignment rebuilt** in `processing/lumamerge.py`: tries feature matching (SIFT), AlignMTB and no alignment, and keeps whichever lines edges up best, checked by an independent score. Warns "may not line up" when unsure. **Mixed-lens brackets**: the frames from the minority lens are left out with a warning instead of failing. **Repeated exposures** are flagged. Other fixes: memory estimate uses the largest frame, ToneSync re-runs give the same result, TrueVertical leaves already-straight photos alone, DataShield copies only an allowed list of camera tags and checks the output for any location data |
| `50aa8bd` | **SceneSense uses a pretrained network** (frozen MobileNetV3-Small with small trained layers on top; weights `models/checkpoints/scenesense_v1.pt`, 2 MB). **AeroSwap** now replaces a sky only when SceneSense is confident the photo is outdoors |

## Results (measured)

| Test | Before this branch | Now |
|---|---|---|
| Pixel 8 brackets fused (house + university) | 15 of 17 | **17 of 17** |
| Brackets with visible misalignment | 8 | Fixed or flagged; 3 carry a "may not line up" warning |
| SceneSense inside/outside, 335 held-out public photos (ADE20K) | 76 wrong, 188 unsure | **0 wrong, 4 unsure** |
| SceneSense room type, 87 held-out interiors | not measured | 66 right, 2 wrong, 19 "other" |
| AeroSwap false sky replacements, 239 public indoor/sky-less photos | 41 (17%) | **1 (0.4%)** |
| AeroSwap real skies replaced, 80 public outdoor photos | not measured | 66 (83%) |
| SceneSense on our own 17 brackets | 8 right, 7 unsure (of 15 that fused) | 16 right, 1 unsure |
| Automated tests | 134 | **164: all pass** (2 skipped need ExifTool, 1 deliberate expected failure) |

Details and how each number was checked: [TESTING.md](TESTING.md).

## Known weaknesses (say these honestly)

- **Tested on few real places:** 2 places from the Pixel 8 plus 16 older brackets. Numbers on public photos are not the same as accuracy on house photos.
- **TrueVertical** is fragile: tiny changes in the input can change its decision, and its 15° limit and focal-length guess were chosen from a small set of photos.
- **EchoLearn** works in tests but has never been used by a real user over time.
- **Dark rooms** stay dark: a brightening step exists but is switched off until tested on more photos.
- **No de-ghosting:** people or things that move between shots leave ghosts; a strong parallax (hand moved a lot) can't be fully fixed.
- **Skies behind trees or in haze** are often left unreplaced (safe, but missed).
- **GPS removal not verified end to end:** needs ExifTool installed.
- **Licence:** SceneSense and AeroSwap v2 were trained on ADE20K, which allows research use only. Fine for the FYP; a commercial product would need other training data.
- The desktop app cannot resume an interrupted batch; the batch tool (IronCore) can.

## Parts of the 28 November report that are out of date

- SceneSense section: it now uses a network; the old rule-based results no longer apply.
- AeroSwap: the "sky brighter than the scene (1.1×)" rule was removed; skies now depend on SceneSense. It has now been tested on real exteriors (3 skies replaced on the Pixel 8 set).
- LumaMerge: alignment is new and lives in `processing/lumamerge.py`.
- Test counts: 164, not 134.

## Next steps

| Item | Who |
|---|---|
| Review this branch, then merge into `main` | Rooman, Hadeed |
| Run the desktop app by hand on the Pixel 8 shoots with every option on | Arham |
| Install ExifTool; run the GPS tests; check a web copy of a phone photo has no location | Arham |
| Shoot 2–3 new houses following [SHOOTING_GUIDE.md](SHOOTING_GUIDE.md); keep one as a locked final test | Arham |
| Move RAW loading and fusion out of `core/prototype.py` into `processing/chromaraw.py` and `processing/lumamerge.py` | Hadeed |
| Resume inside the desktop app | Rooman |
| Update the test report with the new numbers after the new houses | Arham |
| Usability test (5 people, SUS questionnaire) | Arham |
