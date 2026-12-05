# How EstateLens is tested

Three kinds of test, from cheapest to most convincing:

1. **Automated tests** (`tests/`): small generated images with a known right answer. Fast, run on every change.
2. **Public labelled photos** (ADE20K, SkyFinder): hundreds of photos with human labels, for measuring SceneSense and AeroSwap.
3. **Our own shoots**: real brackets, checked by eye and with independent measurements.

**Rule:** "it runs" is not evidence. Every number is checked by something independent of
the code being tested (hand calculations, separate measuring code, human labels).

## 1. Automated tests

`python -m unittest discover -s tests`: **164 tests, all pass** (5 December 2026).

- 2 skipped: GPS removal tests, which need ExifTool.
- 1 expected failure, deliberate: fusing in tiles is not byte-identical to fusing the whole image (tiling is off by default).
- **Planted-fault check:** we deliberately broke the code in 17 ways (10 for the alignment and real-shoot fixes, 7 for SceneSense); the tests caught all 17.

| Module | What the tests check |
|---|---|
| ChromaRaw | Grouping by time, exposure pattern and lens; RAW preferred over JPEG; repeated exposures; mixed lenses |
| LumaMerge | Generated scenes moved by a known amount are realigned within 3 px; impossible movements rejected; fusion unchanged |
| TrueVertical | A known tilt is recovered within 0.1°; too-large or harmful corrections declined |
| SceneSense | Decision rules on chosen probabilities; broken weights mean "unsure"; ADE20K held-out accuracy (when the photos are present) |
| AeroSwap | No sky change unless SceneSense is confident it's outside; night skies left alone |
| ToneSync | Correction lands where aimed and is logged truthfully; re-running gives the same result |
| EchoLearn | Defaults match hand calculations |
| IronCore | Queue, resume, same output as the app |
| DataShield | Size, quality, allowed tags only, location-data scan |

## 2. Public labelled photos

**SceneSense** (trained on 2,236 ADE20K photos; these 335 were kept aside and scored once):

| | Right | Unsure | Wrong |
|---|---|---|---|
| Inside / outside (335 photos) | 331 | 4 | **0** |
| Room type (87 interiors) | 66 | 19 ("other") | 2 |

**AeroSwap** (sky replacement decisions on ADE20K validation photos):

| | Result |
|---|---|
| Photos that must **not** get a new sky (239) | 1 wrongly replaced (0.4%); was 41 (17%) with the old rules |
| Outdoor photos with real sky (80) | 66 replaced (83%); the rest left alone, mostly trees or haze |
| Sky outline accuracy (IoU) | 0.93 (v2) vs 0.63 (v1) |

Caution: these are public photos, not merged real-estate brackets. They show the method
works; they don't prove the same accuracy on house photos.

## 3. Our own shoots

**Pixel 8, 17 brackets** (12 from a house, 5 from the university; ±4 EV, hand-held):

| Check | Result | How it was checked |
|---|---|---|
| Fused | 17 of 17 | Output exists for every bracket |
| Alignment | Large improvement on all 8 previously misaligned brackets; 3 still flagged "may not line up" | Separate phase-correlation measure of leftover movement, plus visual check for double edges |
| Mixed-lens brackets | 2 found, the extra lens left out with a warning | Lens names read from EXIF independently |
| SceneSense inside/outside | 16 right, 1 unsure (a gate) | Labels written by us |
| SceneSense rooms (house) | 3 right, 0 wrong, 6 "other" | Labels written by us |
| Skies replaced | 3 (2 house exteriors, 1 university) | Visual check |

**Older set, 16 brackets** (3 cameras, mostly derelict buildings): see
[test_report_2026-11-28.md](test_report_2026-11-28.md).

Synthetic alignment test: 79 of 80 generated brackets realigned within 3 px.

## What a fair final test looks like

Shoot 2–3 new houses ([SHOOTING_GUIDE.md](SHOOTING_GUIDE.md)), keep one locked until the
end, and report its numbers without changing any setting afterwards.
