# How EstateLens is tested

Three kinds of test, from cheapest to most convincing:

1. **Automated tests** (`tests/`): small generated images with a known right answer. Fast, run on every change.
2. **Public labelled photos** (ADE20K, SkyFinder): hundreds of photos with human labels, for measuring SceneSense and AeroSwap.
3. **Our own shoots**: real brackets, checked by eye and with independent measurements.

**Rule:** "it runs" is not evidence. Every number is checked by something independent of
the code being tested (hand calculations, separate measuring code, human labels).

## 1. Automated tests

`python -m unittest discover -s tests`: **234 tests, all pass, none skipped** (15 December 2026, with ExifTool 13.66 installed; about 4½ minutes).

- The 2 GPS removal tests need ExifTool; without it they are skipped.
- 1 expected failure, deliberate: fusing in tiles is not byte-identical to fusing the whole image (tiling is off by default).
- **Planted-fault check:** we deliberately broke the code in 17 ways (10 for the alignment and real-shoot fixes, 7 for SceneSense); the tests caught all 17.

| Module | What the tests check |
|---|---|
| ChromaRaw | Grouping by time, exposure pattern and lens; RAW preferred over JPEG; repeated exposures; mixed lenses |
| LumaMerge | Generated scenes moved by a known amount are realigned within 3 px; impossible movements rejected; fusion unchanged; the app's step reporting (`progress`) leaves the fused image byte-identical and reports steps in order; **de-ghosting**: on a synthetic bracket the ghost error falls below 40% of before, a still bracket and one with 1 px of leftover misalignment change 0 pixels, the middle frame is returned untouched, movement in the dark frame is found, a frame showing a different picture is skipped with a warning, the brightness curve recovers a known one within 2 levels, the noise estimate matches known noise within 10% on a shaded image |
| TrueVertical | A known tilt is recovered within 0.1°; too-large or harmful corrections declined; with the true focal length a tilt made with a 0.693 lens reads true and the 0.6 guess under-reads it; EXIF focal length to pixels (a 36 mm lens on full frame = image width; a 16:9 crop gives the same as the 4:3 frame; missing/0/absurd tags ignored); stability check: clear lines still corrected, disagreeing or lost re-estimates declined as "unstable" |
| SceneSense | Decision rules on chosen probabilities; broken weights mean "unsure"; ADE20K held-out accuracy (when the photos are present); the default is v3 and v1 still loads; every indoor name from Places365 and Indoor-67 is taught as indoor (a missing one would silently count as outdoor); offices and classrooms stay out of the room layer; retraining only the room layer leaves the inside/outside layer bit-identical |
| AeroSwap | No sky change unless SceneSense is confident it's outside; night skies left alone; training options: haze and sky swap never change the mask, sky swap leaves non-sky pixels untouched, mistakes near the sky edge cost more with edge weighting and the loss is unchanged with it off, one training step runs with every option; scoring: a perfect prediction scores Boundary IoU 1.0 when photos share a camera number (the old code gave 0.61) |
| ToneSync | Correction lands where aimed and is logged truthfully; re-running gives the same result |
| EchoLearn | Defaults match hand calculations |
| IronCore | Queue, resume, same output as the app |
| DataShield | Size, quality, allowed tags only, location-data scan |
| Desktop window | The window builds with the theme; the on/off switches still act as checkboxes with the same defaults; bracket rows are read correctly (Ready, Working, Done, Failed, file, warning); folder cards count only photo files, accept a dropped folder or a dropped photo (its folder is used), and the open-in-Explorer button is not a click on the card; the pipeline view follows a run fed the same signals the worker sends (step strip, current step, cancelled brackets forgotten); every text colour reaches WCAG AA 4.5:1 on its background; the animated buttons are still QPushButtons and leave room for their whole label; the tab pill follows the checked tab; the progress bar's animation doesn't change its value; the end-of-run notice gives the right counts; the now-processing picture is small, keeps portrait photos upright, shows the middle frame of the bracket that started and goes away on a new folder; the Process arrow shows only when idle; in the compare popup the divider follows a mouse move with no button held and stops at the edges, before is drawn left of it and after right of it (checked on the pixels), Home/End move it, Compare appears only on finished rows, the popup opens only for a processed bracket, says it is lining up first, falls back with a note when it can't, and Esc closes it; lining up recovers a known 2° rotation, 8% crop and brightness change on a made-up scene (pixel difference under 6 levels, from over 30), refuses a blank photo and two different scenes, and the canvas never zooms a photo of a different shape; both fonts ship with their licence and load |

## 2. Public labelled photos

**SceneSense v1** (trained on 2,236 ADE20K photos; these 335 were kept aside and scored once):

| | Right | Unsure | Wrong |
|---|---|---|---|
| Inside / outside (335 photos) | 331 | 4 | **0** |
| Room type (87 interiors) | 66 | 19 ("other") | 2 |

One of the 335 turned out to be the same photo as a training photo (cropped slightly
differently; found by the duplicate check below and confirmed by eye), so v1's fair score is
330 / 4 / 0 and rooms 65 / 19 / 2.

**SceneSense v1, v2 and v3** (15 December 2026; `python -m eval.scenesense_eval`). v2 retrained
both layers on ADE20K + Places365; v3 keeps v2's inside/outside layer and has a room layer
trained on house rooms from ADE20K, Places365 and MIT Indoor-67. Three test sets, none used for
training or for any choice:

- ADE20K validation photos (as above)
- Places365: 30 photos per category held back from the 100 downloaded (64 categories)
- MIT Indoor-67: the official test list from MIT, house-room categories only

**Duplicate check:** every test photo was compared with every training photo (cosine of the
frozen network's 576 numbers ≥ 0.95). 109 test photos were copies of training photos, mostly
the same pictures in both ADE20K and Indoor-67; 8 pairs, including the least similar (0.962),
were checked by eye and all were the same photo. They are left out of every score below.

Room type (right / wrong / no answer), on kitchen, bathroom, bedroom, living and child's room photos:

| Test set | v1 | v2 | v3 |
|---|---|---|---|
| ADE20K (55) | 42 / 2 / 11 | 38 / 1 / 16 | 39 / 2 / 14 |
| Places365 (150) | 82 / 5 / 63 | 90 / 2 / 58 | 92 / 2 / 56 |
| Indoor-67 (74) | 52 / 3 / 19 | 48 / 0 / 26 | 51 / 2 / 21 |
| All (279) | 176 / 10 / 93 | 176 / 3 / 100 | **182 / 6 / 91** |

Inside / outside (v3 is the same as v2): Places365, 1,917 photos: v1 1716 right, 57 wrong;
v3 1757 right, 34 wrong. ADE20K (275) and Indoor-67 (207): 0–2 photos differ between versions.

**Is a difference real or luck?** Each pair of versions was compared photo by photo (exact
McNemar test: of the photos only one version gets right, how lopsided is the split?).

| Comparison | Photos right only for the first / only for the second | p |
|---|---|---|
| Inside/outside, Places365, v1 vs v3 | 39 / 80 | **0.0002** (real) |
| Room type, all sets, v1 vs v3 | 16 / 22 | 0.42 (not proven) |
| Room type, ADE20K, v1 vs v2 | 6 / 0 (first run, before Indoor-67) | 0.03 (v2 worse) |

So v3 is better than v1 at inside/outside and about the same at room type; v2 had lost room
type, which v3's house-room layer won. On our own 17 brackets v1, v2 and v3 give the same
answer for every photo. Places365's own labels have some mistakes (a kitchen labelled
"office"), so its numbers carry some label noise.

**AeroSwap** (sky replacement decisions on ADE20K validation photos):

| | Result |
|---|---|
| Photos that must **not** get a new sky (239) | 1 wrongly replaced (0.4%); was 41 (17%) with the old rules |
| Outdoor photos with real sky (80) | 66 replaced (83%); the rest left alone, mostly trees or haze |
| Sky outline accuracy (IoU) | 0.93 (v2) vs 0.63 (v1) |

Bug found and fixed (14 Dec): `eval/aeroswap_eval.py` computed the true sky edge once per
camera number and reused it. Right for SkyFinder (one mask per webcam), wrong for ADE20K or
hand-labelled photos, which share one number: a perfect prediction scored Boundary IoU 0.61
instead of 1.0. The numbers above are not affected (they don't use Boundary IoU on ADE20K).
A test now checks it. **Not yet measured:** AeroSwap on labelled house exteriors (30 photos
are ready for masking in `data\exteriors\`).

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

### DataShield on a real photo (15 Dec)

One Pixel 8 DNG from the house shoot, exported with `python -m processing.datashield`. Only tag names were listed, never values.

| | Original | Web copy | Web copy, "keep GPS" |
|---|---|---|---|
| Location tags (ExifTool, every group) | 16 | **0** | 16 |
| GPS tags (exifread, a second reader) | | **0** | 11 |
| DataShield's own location scan | | nothing | found |
| Make, model, lens, exposure, ISO, focal length, date | | kept | kept |

A plain byte search for the GPS marker (0x8825) is not a valid check: those two bytes occur by chance in the compressed picture (10 times in this file).

### De-ghosting (15 Dec)

- **Synthetic** (`python -m eval.ghost_check`; a room with a window, exposures ×0.25/×1/×4, an object at a different place in each frame; the "ideal" is the same bracket with the object held still): error in the object's area **20.6 → 4.1** levels; elsewhere 0.64 → 2.43 (Mertens spreads tone a little differently); still bracket and 1-px shift: 0 pixels changed.
- **Pixel 8, 17 brackets** (half size, after alignment): 0–5.6% of a frame replaced, no frame skipped, 4 brackets untouched. No ground truth, so judged by eye on before/after crops (`data/ghost_check/real/`, not committed): a TV that changed picture and a finger at the bottom edge are fixed; parts of the TV that by chance matched stay mixed (patchy); window bars that shift against the view (parallax) are only partly fixed. A rule to fill gaps inside moving areas was tried and removed: it changed nothing on these 17.
- **Bug found while testing:** the first version measured noise from the frame differences themselves, so a frame that was completely different raised its own threshold and was flagged 0%, and the 25% safety rule never fired. Noise is now measured in each picture separately (Immerkær 1996; checked against known noise of 2, 5 and 10 levels: 2.0, 5.04, 9.95).

### TrueVertical (15 Dec)

- **Focal length:** simulated camera with the Pixel's lens (0.693 × long side) tilted by a known amount: with the old 0.6 guess a 5/10/15° tilt reads 4.33/8.68/13.05° and the picture is stretched up to 0.9% vertically; with the EXIF value it reads 5.00/10.00/15.00° with no stretch. On the 17 merges no apply/decline decision changed; main-camera tilts read 15–20% larger (e.g. 8.2 → 9.9°), the 13 mm ultra-wide one smaller (10.1 → 6.7°).
- **Stability:** each of the 17 merges also run after four tiny changes the check itself never uses (JPEG quality 92, 1-px crop, 97% size, +3% brightness):

| | check off | check on |
|---|---|---|
| apply/decline flips, 68 tries | 8 | **3** |
| flips from swapping colour order (RGB/BGR), 17 | 2 | 3 |
| photos corrected, of 17 | 9 | 6 |
| widest spread among corrections that were applied | 1.43° (and 0.45° vs 4.87° on one photo) | 0.85° |

  Before, flips were between very different answers (one photo: 4.5° correction or "75°, too large"); now they are between a small consistent correction and leaving the photo alone. Cost: 3 fewer photos corrected (a doubtful 4.5°, an invisible 0.4°, and one probable real 10° whose re-estimates spread 1.3°). The 1° limit was fixed before measuring and not tuned afterwards. 17 photos is a small sample.

### Older set, 16 brackets, 3 cameras (15 Dec, first time the new code saw them; nothing changed afterwards)

- **De-ghosting:** no frame skipped; 0–6.3% of a frame replaced, 4 brackets untouched. The largest (#10, 5 frames) is leaves and branches moving in the wind, and only those were replaced (judged by eye, `data/ghost_check/older/`).
- **Focal length from EXIF:** Samsung NX1100 has the 35 mm tag and follows the zoom (18 mm → 27 mm equiv. → 0.751 × long side; 55 mm → 84 mm → 2.336). **Both Olympus cameras (E-P3, E-M1 Mark II) don't write the 35 mm tag**, only the real focal length (12–34 mm), so they used the 0.6 guess; on Micro Four Thirds at 34 mm the true value is about 2.0.
- **TrueVertical, estimate only:** corrected 12 of 16 with the check off, 5 with it on; flips under the 4 tiny changes 15 → 8 of 64. One photo (#02) gave 12.8° in one run and 17.9° in another.
- **TrueVertical, full app path** (with the "never make it worse" check): 3 of the 7 refused by the stability check are refused by the other checks anyway. The 4 it costs: #10 (1.7°) and #13 (0.9°), no visible difference; #08 (4.2°), unclear by eye; #15 (10.3°), the window frames already looked straight, so that correction was probably wrong.

## What a fair final test looks like

Shoot 2–3 new houses ([SHOOTING_GUIDE.md](SHOOTING_GUIDE.md)), keep one locked until the
end, and report its numbers without changing any setting afterwards.
