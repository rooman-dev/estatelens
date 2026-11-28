# EstateLens: verification report

**Date:** 28 November 2026 · **Tested by:** Arham, with Claude Code · **Code version:** `main` at `792eb27`

## Summary

All nine modules were tested on real camera brackets and on synthetic inputs. Testing
found defects in six modules; the ones that did not need new photos were fixed, each
with tests, and the full pipeline was re-tested afterwards. The pipeline now runs end
to end in the desktop app and the batch tool: RAW grouping, HDR fusion, straightening,
automatic sky replacement, web export and optional tone matching.

The system is designed to **fail safe**: bad straightening is declined, doubtful skies
are left alone, memory shortages fall back to half size, and originals are always kept.
What is **not yet proven** is output quality on real properties: the test photos contain
only 4 furnished rooms and no house exteriors. Three settings were chosen from these
photos and must be confirmed on new shoots (see "Settings to confirm").

## Scope and conditions

- **Real data:** 55 RAW exposures (plus matching camera JPEGs) from 3 cameras (Samsung NX1100, Olympus E-P3, Olympus E-M1 Mark II), forming **16 brackets** of 3, 4 and 5 shots. A 15-exposure subset (5 brackets) was used for the first runs. Only 4 brackets show furnished homes; the rest are derelict interiors and outdoor ruins. None is a house exterior. No file carries GPS coordinates.
- **Synthetic data:** 11 generated bracket types for a stress test (see below), and small generated scenes in the automated tests.
- **Environment:** Python 3.13.3 (CLAUDE.md says 3.14, which is not installed; all pinned packages install on 3.13.3). ExifTool is **not installed**; pytest is not installed (the suite runs with `unittest`); CUDA is unavailable (the driver does not support it), so the model runs on the CPU.
- **Resolution:** half size (about 5 MP) for all runs. This laptop usually has under 1 GB of free memory; a full-size run was not attempted.
- **Outputs:** all test outputs are in `data/step3_out/` (gitignored, local only).

## Results by module (current state)

| Module | How it was tested | Result | Remaining bugs or weaknesses | Severity |
|---|---|---|---|---|
| **ChromaRaw** (RAW loading, bracket grouping; in `core/prototype.py`) | 16 real brackets checked against EXIF read independently; real-RAW tests on 3 cameras; 20+ grouping tests; stress test | All 16 brackets grouped correctly; RAW preferred over matching JPEGs; exposures decode in order. **Fixed:** back-to-back brackets ≤10 s apart no longer merge (uses the camera's exposure-compensation pattern); no-EXIF folders no longer cut 5/7-shot brackets (user sets frames per bracket); JPEG-only brackets are flagged | `.CR3`, `.RAF`, `.RW2`, `.HEIC` not read. Manually bracketed shots of different rooms <10 s apart, with no compensation pattern, still merge (nothing in the files separates them). Still lives in the prototype file | Medium |
| **LumaMerge** (Mertens fusion, CLAHE) | 16 real brackets vs camera exposures; CLAHE change maps; window brightness profiles; fusion tests; stress test (near-black, blown-out, featureless, greyscale, odd sizes) | Window detail recovered; no visible CLAHE grid or halos; never crashed on any input. **Fixed:** the batch tool now fuses like the app (difference 8.24 → 0.000 levels) | **No de-ghosting:** movement between shots will ghost. Rooms come out dark (median lightness 26–33/100); fusion values above 1.0 are clipped, so windows can stay white. Alignment returned a 63 px shift on synthetic frames with large perfectly flat areas (not seen on real frames). 8-bit conversion truncates (~0.5 level, nit) | Medium |
| **TrueVertical** (perspective) | Known-tilt tests; 16 real brackets with visual checks; profiling | **Fixed:** the 3 damaging corrections (16.6–27°) are now declined (maximum 15°, and "never make it worse"); 8 good corrections unchanged; **2.9× faster** with bit-identical results; each row states the decision | **Numerically fragile:** reordering tied values in a sort alone changed its decision on 15 of 16 photos. The 15° limit was chosen from these photos. Declines often on cluttered scenes | Medium |
| **AeroSwap** (sky replacement) | Model v1 vs v2 on 404 ADE20K validation images and 8 real photos; 29 tests; full GUI workflow; stress test | v2 trained (sky IoU 0.63 → 0.93 on ADE20K validation). Replaces only real sky: ceilings, walls, glass, interiors, night and dusk photos are left alone. Runs automatically during Process; untouched version kept | **Not tested on house exteriors.** Strict rules skipped some real skies (sky behind trees, roof covering the top edge). v2 was selected on the same validation images | Medium (unproven, not unsafe) |
| **SceneSense** (scene type) | Synthetic interior/exterior scenes with known answers; 16 real photos; 5 tests | Clear exteriors and interiors recognised confidently; featureless frames come out "unsure" (fails safe) | Room types unreliable (non-kitchens labelled "kitchen"). The earlier "never says exterior" came from the photo set having no proper exteriors. Thresholds untuned | Medium |
| **ToneSync** (shared look across a shoot) | 11 tests; re-measurement with independent code; full app and batch runs | **Fixed:** corrections now land where aimed and the log is truthful (old: −3.39 logged, −0.92 achieved; now within 0.03 on test rooms). **Connected:** optional "Match tone" step (off by default), interiors and exteriors separately, `_untoned` copy kept | Never tested on a single real property shoot. A slider change on one bracket doesn't re-match the shoot (press Process again) | Low–Medium |
| **EchoLearn** (learned slider defaults) | 5 tests against hand calculations | Defaults, averaging and reset all match hand calculations | Learns per SceneSense room label, which is unreliable | Low |
| **IronCore** (batch queue, resume) | Hard kill during a job and restart, several times; database inspected; tests | Resumes correctly every time. Records sky, web, memory and tone decisions per job. Same images as the app | The desktop app itself cannot resume a batch | Low |
| **DataShield** (web export, GPS removal) | Web copies on all 16 brackets in app and batch; 7 tests | Every bracket gets a web copy at most 2048 px, quality 85, re-exported after edits. **Connected** to Process ("Web export", on by default) | **GPS removal unverified:** ExifTool is missing, so no metadata is copied at all. Two GPS tests are written and run automatically once ExifTool is installed | **High** until verified |

Supporting changes: a **memory guard** fuses a bracket at half size when full size won't fit in free memory (needs ~3.6 GB for 3 × 20 MP; tested in app and batch). "Half size" is on by default.

## Fixed during testing

| Problem found | Fix | Commit |
|---|---|---|
| No tests for grouping, fusion, perspective, tiling | 30 regression tests (6 of 6 planted faults caught) | `e2cc7a9` |
| Sky replacement experimental and unused | AeroSwap module, v2 model, GUI connection; automatic during Process | `d8584d9`, `32e1e07`, `7487fd9`, `069d0b3` |
| `main.py` was a 1,212-line copy of the GUI | Now a 5-line launcher | `7487fd9` |
| Web export not in the app | DataShield step in app and batch | `049dc53` |
| TrueVertical damaged 3 photos | 15° limit; "never make it worse" | `acd942d` |
| Full-size runs could exhaust memory | Memory guard; half size by default | `532b53f` |
| SceneSense, EchoLearn, ChromaRaw RAW reading untested | Tests | `a874141` |
| ToneSync missed its target and overstated it in the log | Aims at the measured target; logs what was achieved | `da72737` |
| Brackets ≤10 s apart merged | Split on repeated exposure | `a87a76d` |
| JPEG-only input not flagged | Warning in the row | `8f211af` |
| Batch output 7.8 levels brighter than the app's | Batch fuses whole images like the app | `3e89cce` |
| Straightening decision invisible | Shown in each row; tooltips | `be8b691` |
| ToneSync built but unused | Optional "Match tone" step | `ff5aa41` |
| TrueVertical up to 12 s per photo | 2.9× faster, identical results | `822cb75` |
| Night photo got a daytime sky (stress test) | Sky must be at least 40/100 lightness | `fa3789c` |
| No-EXIF 5/7-shot brackets cut into threes (stress test) | "Frames per bracket" box, only when needed | `792eb27` |

## Automated tests

- **134 tests: 131 pass, 2 skipped, 1 expected failure.**
- The **2 skipped** tests are the GPS-removal tests; they run automatically once ExifTool is installed.
- The **expected failure** is deliberate: multi-tile fusion is not byte-identical to whole-image fusion by design (tiling is now off by default).
- Tests that read the local RAW folder skip themselves on machines without it (RAW files are not committed).
- Fusion and equivalence tests run OpenCV single-threaded: with 8 threads, two identical fusions differ by up to 6×10⁻⁷.
- Each fix's test was checked to fail on the old code where that could be shown (for example ToneSync's logging test).

## End-to-end runs on real data (16 brackets)

| Run | Result |
|---|---|
| Desktop app, all options on (half size, align, straighten, sky, web, tone) | 16 fused, 0 failed; each row lists straightening, sky, web and tone outcomes; `_untoned` and `_nosky` files exist exactly where expected |
| App: manual sky preview, choose sky, save | Works on the replaced-sky bracket; originals unchanged byte for byte |
| App: slider change; unticking options | Sky survives a slider change; unticking removes the sky / web / tone copies |
| App: full size requested on ~0.5 GB free | 5/5 brackets fell back to half size with the reason shown |
| IronCore, hard kill during job 3 and restart | 16/16 complete; only the interrupted job re-ran |
| IronCore `--tone-sync` | Same tone decisions as the app |
| App vs batch output | 4 of 5 essentially identical (mean difference 0.000; a few pixels differ by 3–8 levels from OpenCV multithreading); 1 differs by a 3×2 px crop |

## Stress test (11 synthetic bracket types)

Run through the batch tool and the app's per-bracket path with every option on. **11 of 11 pass**: no crash, no dropped frames, web copies at most 2048 px.

| Scenario | Outcome |
|---|---|
| 320×240; odd 777×1001 portrait (5 shots); 3000×2000, 7 shots, full size requested | Processed; the 7-shot bracket fell back to half size (~3.3 GB needed) |
| JPEG only; greyscale TIFFs; no EXIF (two brackets; one leftover frame) | Processed; leftover frame reported |
| Near-black | Processed; **no daytime sky** ("too dark, night or dusk") |
| Blown-out; featureless | Processed; sky left alone |
| Frames of different sizes | Job failed with "frames have different sizes"; the batch carried on |

## Settings to confirm on new shoots

These values were chosen from the test photos. They are named settings in the code, with their origin written next to them.

| Setting | Value | Chosen from |
|---|---|---|
| TrueVertical maximum correction | 15° | Good corrections ≤10.6°, damaging ≥16.6° on these 16 photos |
| AeroSwap "sky brighter than the scene" | 1.1× | 8 photos |
| AeroSwap minimum sky lightness | 40/100 | Between dusk and the one real replaced sky (60/100) |
| AeroSwap "sky reaches the top" | 30% of the top strip | First guess; already too strict on 2 photos |

## Open items

| Item | Owner |
|---|---|
| Install ExifTool; run the GPS tests; check a phone photo with real GPS | Arham |
| Shoot 2–3 real properties (RAW brackets, interiors and exteriors, label sheet); label 30–50 exterior skies; confirm the settings above | Arham |
| De-ghosting (needs shots with movement) | Build |
| Make TrueVertical robust to tiny input changes | Build |
| Other RAW formats, if the shooting camera uses one | Build |
| Resume inside the desktop app | Build, with Rooman |
| Move ChromaRaw and LumaMerge out of the prototype into `processing/` | Hadeed |
| Review the changes pushed to `main` | Rooman, Hadeed |
| Usability test (5 people, SUS questionnaire); requirement-to-evidence mapping | Arham |

## Repository notes

- **`.gitignore` gaps:** model weights are not ignored (v1 and v2, about 8 MB each, are committed deliberately); `*.db` is ignored only inside `data/`.
- **CLAUDE.md** states Python 3.14; this machine uses 3.13.3. Its module description predates today's changes.
- The handover document described in the original brief (`EstateLens_Handover.md`) does not exist in the repository.
- The Colab notebook used to train AeroSwap v2 is kept locally in `data/colab/` and is not committed; the training recipe is in `models/checkpoints/README.md`.
