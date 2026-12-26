# Project status

**Last updated:** 15 December 2026 · **Branch:** `main` (`fix-real-shoot-problems` merged on 15 Dec, before team review)

## In one paragraph

All nine modules run end to end in the desktop app and in the batch tool. Since the
28 November report, the pipeline was tested on **17 new brackets shot on a Pixel 8**
(one house and the university), which exposed real problems: hand-held brackets did not
line up, some brackets mixed two lenses, and scene detection was unreliable. These are
fixed with general rules (not tuned to these 17 photos), and SceneSense now uses a small
neural network. Since 25 December the app uses **SceneSense v4** ([TESTING.md](TESTING.md)). Before it came **v3** (15 December), retrained with Places365
and MIT Indoor-67: fewer inside/outside mistakes than v1 (a proven difference), room type
about the same. The work is ready for team review. What is still unproven: results on
more houses and AeroSwap on labelled house exteriors (30 photos ready for masking), and the
desktop app hasn't been rerun by hand since these changes. GPS removal is now confirmed on a
real Pixel 8 photo (15 Dec).

## What changed on this branch

| Commit | What it does |
|---|---|
| `b2b00c1` | **Alignment rebuilt** in `processing/lumamerge.py`: tries feature matching (SIFT), AlignMTB and no alignment, and keeps whichever lines edges up best, checked by an independent score. Warns "may not line up" when unsure. **Mixed-lens brackets**: the frames from the minority lens are left out with a warning instead of failing. **Repeated exposures** are flagged. Other fixes: memory estimate uses the largest frame, ToneSync re-runs give the same result, TrueVertical leaves already-straight photos alone, DataShield copies only an allowed list of camera tags and checks the output for any location data |
| `d3a3013` | **SceneSense uses a pretrained network** (frozen MobileNetV3-Small with small trained layers on top; weights `models/checkpoints/scenesense_v1.pt`, 2 MB). **AeroSwap** now replaces a sky only when SceneSense is confident the photo is outdoors |
| `dfff0bf` (8 Dec) | **Desktop app redesigned, look only.** Three-column layout (source and brackets / before-after / settings), warm near-black colours with one gold accent (large surfaces stay dark and close to neutral so they don't change how the photos' colours look), pill-shaped buttons, rounded cards and condensed labels after governex.vercel.app, small hover/press movements on buttons, folder cards and list rows, a sliding Settings/Pipeline tab, photos that cross-fade in, and a corner notice when a run ends (all switched off when Windows' Animation effects setting is off), on/off switches with a one-line explanation each, status tags on bracket rows, red Cancel while processing, Ctrl+O to choose a folder, and folder cards that show the chosen folder's name, location and photo count, accept a dragged folder or photo, and open the folder in File Explorer. **Compare popup:** a Compare button on every finished bracket row (and under the photos) opens a before/after comparison in one frame, with a divider that follows the mouse; display only, it reuses the preview images already decoded. Because straightening rotates and crops the result and the merge lines up to a different frame, the popup first warps the before photo onto the result (OpenCV SIFT points, a RANSAC homography, sanity checks on the warp; 0.8–0.9 s on a background thread for the two Pixel 8 brackets tried, 413 and 171 matching points, then cached), so edges continue across the divider; when the match isn't trustworthy each photo is shown whole and unzoomed, with a note. **Fonts:** Plus Jakarta Sans and Archivo Narrow (SIL Open Font License) ship in `ui/assets/fonts/` with their licences; the minimum window width went from 1100 to 1140 px so the wider text still fits. **Now-processing picture:** the Pipeline tab shows the middle exposure of the bracket being worked on (the camera's embedded preview for RAW files, 16–32 ms to read on the Pixel 8 files, loaded on a background thread). **Live pipeline view:** a Pipeline tab and a strip on each bracket row show which of the ten steps (memory check, read, align, merge, straighten, contrast and save, scene, sky, web, tone) each bracket is on, with each step's result and time. To feed it, `fuse_to_image()` and `prepare_frames()` in `core/prototype.py` take an optional `progress` callback; without it (the batch tool) they behave exactly as before, and a test checks the output is byte-identical either way. **When the prototype is replaced by `processing/chromaraw.py` and `processing/lumamerge.py`, that callback has to move with it**, or the read/align/merge/straighten steps stop updating. All text meets WCAG AA contrast. No processing step, setting or default changed; checked by running the app on the Pixel 8 shoots and by the full test suite |
| `d2c7af0` (14–15 Dec) | **SceneSense v3 is the default** (`models/checkpoints/scenesense_v3.pt`; v1 kept). New: `models/prepare_places.py`, `models/prepare_indoor67.py` (house rooms only), `--base` and a feature cache in `models/train_scenesense.py` (`--out` now required), `eval/scenesense_eval.py` (three test sets plus a duplicate check). **AeroSwap**, nothing changed in the app: training options `--haze`, `--sky-swap`, `--sky-bank`, `--edge-weight`, `--init` in `models/train_aeroswap.py` (all off by default), `--flip` and `.pt` loading in `eval/aeroswap_eval.py`, its Boundary IoU bug fixed, `eval/make_exterior_set.py` for hand-labelled exteriors, and a Colab notebook for an AeroSwap v3 run (in `data/colab/`, not committed). ExifTool installed on the test laptop |
| `cbb67b5` (15 Dec) | **LumaMerge de-ghosting** (`processing/lumamerge.py` `remove_ghosts`, on by default, `DEGHOST`): where something moved between shots, the other frames are replaced by what the middle frame predicts at their brightness, so the merge shows the thing once. Runs in `prepare_frames()`, so the app and the batch tool both get it; a frame where more than 25% changed is left alone with a warning. **TrueVertical** (`core/truevertical.py`, Rooman's module, changes for their review): (1) uses the lens's focal length from EXIF (`FocalLengthIn35mmFilm`) instead of guessing 0.6 × the long side; (2) a **stability check**: a correction is applied only if three slightly altered copies of the photo (½-pixel shift, 95% size, light blur) all get one within 1° |

## Results (measured)

| Test | Before this branch | Now |
|---|---|---|
| Pixel 8 brackets fused (house + university) | 15 of 17 | **17 of 17** |
| Brackets with visible misalignment | 8 | Fixed or flagged; 3 carry a "may not line up" warning |
| SceneSense inside/outside, 335 held-out public photos (ADE20K) | 76 wrong, 188 unsure | **0 wrong, 4 unsure** |
| SceneSense room type, 87 held-out interiors | not measured | 66 right, 2 wrong, 19 "other" |
| AeroSwap false sky replacements, 239 public indoor/sky-less photos | 41 (17%) | **1 (0.4%)** |
| AeroSwap real skies replaced, 80 public outdoor photos | not measured | 66 (83%) |
| SceneSense on our own 17 brackets | 8 right, 7 unsure (of 15 that fused) | 16 right, 1 unsure (same with v3) |
| SceneSense v3 vs v1, inside/outside, 1,917 held-out Places365 photos | (v1) 57 wrong | **34 wrong** (p = 0.0002) |
| SceneSense v3 vs v1, room type, 279 held-out rooms (3 datasets) | (v1) 176 right, 10 wrong | 182 right, 6 wrong (p = 0.42, not proven) |
| De-ghosting, synthetic bracket with a moving object (`eval/ghost_check.py`) | ghost error 20.6 levels | **4.1** (still bracket and 1-px shift: 0 pixels changed) |
| De-ghosting on the 17 Pixel 8 brackets | (not done) | 0–5.6% of a frame replaced; none skipped. TV picture and a finger at the lens edge fixed; window bars (parallax) only partly |
| TrueVertical tilt on a simulated 15° tilt (24 mm lens) | read as 13.05° | **15.00°** (EXIF focal length) |
| TrueVertical decision flips under 4 tiny changes, 17 merges × 4 | 8 of 68 | **3 of 68**; photos corrected 9 → 6 (colour-order test: 2 → 3 flips, see TESTING) |
| Older 16 brackets (3 cameras), first run of the new code | | De-ghosting: no frame skipped, wind-blown leaves fixed. TrueVertical corrections 12 → 5 (estimate only); in the app the check costs 4, of which one (10.3°) looked wrong anyway. Olympus files have no 35 mm focal tag → old guess |
| AeroSwap on 13 public house exteriors (masks drafted by rules, checked by AI; hard cases left out) | not measured | v2 sky IoU **0.74** (v1 0.30, brightness rule 0.28); app replaced 5 of 7 real skies, **0 of 6** sky-less photos |
| ToneSync on house 1 interiors (9 photos), yardsticks it doesn't use | not measured | first version (over-cap photos skipped): 5 of 9 corrected, ΔE00 between photos −13%, brightness spread −7%. **Capped move (16 Dec): 9 of 9, ΔE00 −75%, brightness spread −79%**, colour cast −47%; contrast and clipping unchanged |
| DataShield on a real Pixel 8 photo with GPS (16 location tags) | not checked | **0 location tags** in the web copy (ExifTool, exifread and DataShield's own scan agree); camera details kept; 16 back with "keep GPS" |
| Automated tests | 134 | **235: all pass, none skipped** (1 deliberate expected failure; run 16 Dec with ExifTool 13.66) |

Details and how each number was checked: [TESTING.md](TESTING.md).

## Known weaknesses (say these honestly)

- **Tested on few real places:** 2 places from the Pixel 8 plus 16 older brackets. Numbers on public photos are not the same as accuracy on house photos.
- **TrueVertical** is still sensitive on photos with few straight lines: the stability check turned wild answers (4.5° vs 75° on the same photo) into "left as is", but 3 of 68 tiny changes still flip apply/leave, and it now leaves 3 more of our 17 photos uncorrected (one probably had a real 10° tilt). Its 15° limit was chosen from a small set of photos. Photos without the 35 mm focal tag still use the 0.6 guess: both our Olympus cameras are like that.
- **EchoLearn** works in tests but has never been used by a real user over time.
- **Dark rooms** stay dark unless **Brighten dark rooms** in Colour is on. It is off by default; tested on 17 photos.
- **De-ghosting is new and lightly tested:** checked on one synthetic scene and our 17 brackets (no ground truth for those, judged by eye). Replaced areas are a little noisier (they come from one exposure), parts of a moving TV picture that by chance matched aren't caught, and near objects that shift against far ones (parallax) are only partly fixed.
- **Skies behind trees, in haze, or in small patches between buildings** are often left unreplaced (safe, but missed): 2 of 7 skies on the public exterior test, which left the hardest cases out.
- **SceneSense room type:** v4 (25 Dec, a network that learned places) leaves about 1 in 9 room photos as "other" (v3: about 1 in 4).
- **Public datasets overlap** (checked again 26 Dec, also against the 1.8 million photos v4's network learned from: 131 more test photos left out, see [TESTING.md](TESTING.md)): 109 test photos turned up as copies of training photos across ADE20K, Places365 and Indoor-67. They are left out of all SceneSense scores, but any number from before 15 Dec that mixed these sets would have been too kind.
- **Licence:** SceneSense (ADE20K, Places365, MIT Indoor-67) and AeroSwap v2 (ADE20K) were trained on data that allows research use only. Fine for the FYP; a commercial product would need other training data.
- The desktop app cannot resume an interrupted batch; the batch tool (IronCore) can.

## Parts of the 28 November report that are out of date

- SceneSense section: it now uses a network; the old rule-based results no longer apply.
- AeroSwap: the "sky brighter than the scene (1.1×)" rule was removed; skies now depend on SceneSense. It has now been tested on real exteriors (3 skies replaced on the Pixel 8 set).
- LumaMerge: alignment is new and lives in `processing/lumamerge.py`.
- Test counts: 235, not 134.
- LumaMerge now de-ghosts; TrueVertical uses EXIF focal length and a stability check.
- SceneSense held-out score: v1's 331 right included one photo that was also in training (fair: 330); the app now uses v3 (see Results).

## Next steps

| Item | Who |
|---|---|
| Review the 15 Dec merge into `main` (it went in before review); history was rewritten that day, so re-clone or reset to `origin/main` first | Rooman, Hadeed |
| Review the TrueVertical changes (EXIF focal length, stability check, 1° limit) in `core/truevertical.py` | Rooman, Hadeed |
| Run the desktop app by hand on the Pixel 8 shoots with every option on | Arham |
| Shoot 2–3 new houses following [SHOOTING_GUIDE.md](SHOOTING_GUIDE.md); keep one as a locked final test | Arham |
| Move RAW loading and fusion out of `core/prototype.py` into `processing/chromaraw.py` and `processing/lumamerge.py` | Hadeed |
| Resume inside the desktop app. Agreed design (16 Dec): offer "N of M done, continue or start again?" only when the last run on that folder never finished (app closed mid-run, power off, crash); after a normal finish or **Cancel**, start fresh; warn if settings changed; always redo the interrupted bracket; reuse IronCore's queue in data/estatelens.db | Rooman (with Arham) |
| AeroSwap: glance-approve the 13 masks in `data\exteriors\APPROVE_ME.jpg`; judge on the new house exteriors before any v3 Colab run | Arham |
| Judge SceneSense v4 (Places365 ResNet-18, default since 25 Dec) on the new houses | Arham |
| Update the test report with the new numbers after the new houses | Arham |
| Usability test (5 people, SUS questionnaire) | Arham |
