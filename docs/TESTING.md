# How EstateLens is tested

Three kinds of test, from cheapest to most convincing:

1. **Automated tests** (`tests/`): small generated images with a known right answer. Fast, run on every change.
2. **Public labelled photos** (ADE20K, SkyFinder): hundreds of photos with human labels, for measuring SceneSense and AeroSwap.
3. **Our own shoots**: real brackets, checked by eye and with independent measurements.

**Rule:** "it runs" is not evidence. Every number is checked by something independent of
the code being tested (hand calculations, separate measuring code, human labels).

## 1. Automated tests

`python -m unittest discover -s tests`: **554 tests: 549 pass, 4 skipped, 1 expected failure** (28 December 2026, with ExifTool installed and `PYTHONUTF8=1`; each test class on its own, three at a time, about 7 and a half minutes). The 4 skipped tests need local photos that were not on the machine.

- The 2 GPS removal tests and 3 Urdu-path metadata tests need ExifTool; without it they are skipped.
- 1 expected failure, deliberate: fusing in tiles is not byte-identical to fusing the whole image (tiling is off by default).
- **Planted-fault check:** we deliberately broke the code in 17 ways (10 for the alignment and real-shoot fixes, 7 for SceneSense); the tests caught all 17.

| Module | What the tests check |
|---|---|
| ChromaRaw | Grouping by time, exposure pattern and lens; RAW preferred over JPEG; repeated exposures; mixed lenses |
| LumaMerge | Generated scenes moved by a known amount are realigned within 3 px; impossible movements rejected; fusion unchanged; the app's step reporting (`progress`) leaves the fused image byte-identical and reports steps in order; **de-ghosting**: on a synthetic bracket the ghost error falls below 40% of before, a still bracket and one with 1 px of leftover misalignment change 0 pixels, the middle frame is returned untouched, movement in the dark frame is found, a frame showing a different picture is skipped with a warning, the brightness curve recovers a known one within 2 levels, a missing middle exposure is made only for a repeated frame next to a gap over 5 stops, and matches what the camera would have taken within half a level, a wall whose colours clip one after the other is not taken for movement, the noise estimate matches known noise within 10% on a shaded image |
| TrueVertical | A known tilt is recovered within 0.1°; too-large or harmful corrections declined; with the true focal length a tilt made with a 0.693 lens reads true and the 0.6 guess under-reads it; EXIF focal length to pixels (a 36 mm lens on full frame = image width; a 16:9 crop gives the same as the 4:3 frame; missing/0/absurd tags ignored); stability check: clear lines still corrected, disagreeing or lost re-estimates declined as "unstable"; the same exposures give exactly the same correction whether merged whole or in tiles, and with ±1 level of noise |
| SceneSense | Decision rules on chosen probabilities; broken weights mean "unsure"; ADE20K held-out accuracy (when the photos are present); the default is v4, v3 answers if its file is broken, and v1 still loads; every indoor name from Places365 and Indoor-67 is taught as indoor (a missing one would silently count as outdoor); offices and classrooms stay out of the room layer; retraining only the room layer leaves the inside/outside layer bit-identical |
| AeroSwap | No sky change unless SceneSense is confident it's outside; night skies left alone; white, dark and orange clouds inside the sky are fully replaced, outline included, also at the top edge of the photo, while a white wall touching the sky, a dark or pale bird, a white pole and a hazy hill are not; old sky left beside a roof goes and the roof stays; the model's fade at the frame edge is filled only where it is sky; "around trees" is said only when the unsure area has fine detail; training options: haze and sky swap never change the mask, sky swap leaves non-sky pixels untouched, mistakes near the sky edge cost more with edge weighting and the loss is unchanged with it off, one training step runs with every option; scoring: a perfect prediction scores Boundary IoU 1.0 when photos share a camera number (the old code gave 0.61) |
| ToneSync | Correction lands where aimed and is logged truthfully; re-running gives the same result; a photo over the cap moves exactly the cap (12 L); across random galleries the applied change never exceeds either cap (both caps reached in the test); groups of 2 are left alone |
| EchoLearn | Defaults match hand calculations |
| IronCore | Queue: sky, web and tone results recorded per job, older databases gain the new columns; same output as the app. **Resume after a crash has no automated test**: it was tested by hand on 28 Nov (hard kill mid-job and restart, several times, database inspected; see [test_report_2026-11-28.md](test_report_2026-11-28.md)) |
| DataShield | Size, quality, allowed tags only, location-data scan |
| Manual settings | A photo without values of its own gets the shoot's; only the changed photo and only its later steps run again (merging again would fail the test); an angle set by hand works where the automatic step declined, and the automatic angle set by hand gives the automatic picture; neutral Brightness, Warmth and Shadows return the very same image; an Export change remakes only the web copy; Auto on, Reset and going back to 0 give the automatic file byte for byte; Copy to all asks with the number of photos that change and leaves other steps alone; a failed update keeps the old files and values; values survive Resume, Start over and reopening; a finished shoot reopens as Done; EchoLearn learns only from contrast and colour strength |
| Room Light | The light formula against numbers worked out by hand; no bulbs and Darken room at 0 give the same photo, bit for bit; surfaces facing away get no light; the total gain stays under 4; nothing lit goes above 238 of 255 unless it already was, and nothing gets darker; Darken room equals Night look; no light leaks over the edge of a near thing (made-up scene); a new file every time, without location, and nothing left after a failed save; the depth network works with the internet blocked and moves to the processor if the graphics card fails; dragging, three bulbs with their own settings, the original while held, no handles in the saved file; a missing model or photo closes the window with a plain message; the menu opens it only for a finished photo |
| Desktop window | The window builds with the theme; the on/off switches still act as checkboxes with the same defaults; bracket rows are read correctly (Ready, Working, Done, Failed, file, warning); folder cards count only photo files, accept a dropped folder or a dropped photo (its folder is used), and the open-in-Explorer button is not a click on the card; the pipeline view follows a run fed the same signals the worker sends (step strip, current step, cancelled brackets forgotten); every text colour reaches WCAG AA 4.5:1 on its background; the animated buttons are still QPushButtons and leave room for their whole label; the tab pill follows the checked tab; the progress bar's animation doesn't change its value; the end-of-run notice gives the right counts; the now-processing picture is small, keeps portrait photos upright, shows the middle frame of the bracket that started and goes away on a new folder; the Process arrow shows only when idle; in the compare popup the divider follows a mouse move with no button held and stops at the edges, before is drawn left of it and after right of it (checked on the pixels), Home/End move it, Compare appears only on finished rows, the popup opens only for a processed bracket, says it is lining up first, falls back with a note when it can't, and Esc closes it; lining up recovers a known 2° rotation, 8% crop and brightness change on a made-up scene (pixel difference under 6 levels, from over 30), refuses a blank photo and two different scenes, and the canvas never zooms a photo of a different shape; both fonts ship with their licence and load; a slider move on an uncached photo says "Updating…" on its row and leaves the tab alone; a portrait RAW reports its upright size; the perspective crop is named only when the photo was straightened; the Compare button never overlaps the line above it; a parent folder offers the subfolders that have photos |
| Step strip and previews | Nine steps in the real order; results only from real reports ("Not run", "No preview saved" otherwise); Before is the previous step's true output; every control is on its step; previews are at most 1200 px, 10 photos in memory, never change the output file and never stop a run |
| Work page | Nothing overlaps or is cut off at 1440x900 and 1366x700 (all nine modules); Both, Slide and Result; small exposures beside a large merge; zoom buttons; histogram counts; dropping a folder; Close shoot is refused during a run; the hover card; Follow live off and on; short list state against the full warnings |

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

**SceneSense v3 and v4** (25 December 2026, test photos checked again on 26 December). v4 uses v3's
recipe, but its frozen network is a ResNet18 taught on Places365. Its small layers learned from 2,839
ADE20K photos (v3: 2,236, a different selection, as v3's list was lost), and the same Places365 (4,480
training photos) and Indoor-67 sources. The extra photos are not what made it better: v3's network
trained on v4's photos scores the same as v3 (2,660 right against 2,663; rooms 337 against 338, first run).
Settings were chosen on training photos only. The original list of 335 ADE20K test photos was lost
too, so all 864 ADE20K validation photos of those scene types are used, and these numbers can't be
compared with the tables above.

**Was any test photo used for training?** Yes, some were; all we found are now left out.

| Check on the 3,037 test photos | Found |
|---|---|
| Same photo name in our 11,145 training photos | 0 |
| Same file or same pixels | 5 (already left out in the first run) |
| Copies by network features (cosine 0.95 or more, the first run's only check) | 201 left out, 2,836 stayed |
| Of those 2,836: same picture or same place as one of our training photos (image hashes, features, detail matching; each pair looked at) | **36** left out |
| Of the rest: same picture or same place in the ResNet18's own training photos, all 1,803,460 of Places365-Standard | **95** left out (59 are copies; 90 are Places365 test photos) |
| Test photos left | **2,705, of which 457 rooms** |

The 131 new ones are listed in `eval/scenesense_left_out.txt`. The Places365 photos came from a public
copy (`ljnlonoljpiljm/places365-256px` on Hugging Face) with exactly the official number of photos;
it has no original file names, so there only pictures could be compared. As a control, 304 test photos
were shrunk and saved again: all 304 were found. A photo of the same place from a very different
angle can still be missed. v3's network learned from ImageNet, which was not compared; a match there could
only help v3. Our own 17 photos were taken in late 2026, years after these datasets.

Right / wrong / no answer, on the photos left (`python -m eval.scenesense_eval`):

| Test set | Inside/outside v3 | v4 | Room type v3 | v4 |
|---|---|---|---|---|
| ADE20K (688; 240 rooms) | 683 / 0 / 5 | 687 / 0 / 1 | 183 / 6 / 51 | 220 / 2 / 18 |
| Places365 (1,823; 142 rooms) | 1667 / 34 / 122 | 1742 / 27 / 54 | 87 / 1 / 54 | 120 / 0 / 22 |
| Indoor-67 (194; 75 rooms) | 186 / 0 / 8 | 193 / 0 / 1 | 51 / 2 / 22 | 65 / 0 / 10 |
| All (2,705; 457 rooms) | 2536 / 34 / 135 | **2622 / 27 / 56** | 321 / 9 / 127 | **405 / 2 / 50** |

First run, before the new check (2,836; 478 rooms): 2663 / 34 / 139 and 2750 / 27 / 59; rooms
338 / 10 / 130 and 425 / 2 / 51.

- Photos right only for v3 / only for v4: inside/outside 18 / 104, room type 5 / 89 (both p < 0.0001, real).
- Wrong answers alone: rooms 9 to 2 (p = 0.065) and inside/outside 34 to 27 (p = 0.19). **Neither is proven.**
- "No answer" for rooms means the app says "other". In 19 of v4's 50 (v3: 25 of 127) the network itself
  chose "other" with 60% or more, which can also be called wrong.

**Our 17 photos with v4**, as the app answers (it judges the straightened photo before contrast and colour):

| Photo | Correct | v4 says | Confidence | |
|---|---|---|---|---|
| House 1, photo 1 | bedroom-living | bedroom-living | 99% | right |
| House 1, photo 2 | bedroom-living | bedroom-living | 90% | right |
| House 1, photo 3 | bedroom-living | bedroom-living | 74% | right |
| House 1, photo 4 | bedroom-living | bedroom-living | 99% | right |
| House 1, photo 5 | bedroom-living | bedroom-living | 96% | right |
| House 1, photo 6 | bedroom-living | bedroom-living | 69% | right |
| House 1, photo 7 | bedroom-living | other | 85% | **wrong** |
| House 1, photo 8 | bedroom-living | other (best guess bedroom-living, 51%; 60% needed) | not sure | **no answer** |
| House 1, photo 9 | kitchen | kitchen | 95% | right |
| House 1, photo 10 | exterior | exterior | 99% | right |
| House 1, photo 11 | exterior | other (60% outside; 80% needed) | not sure | **no answer** |
| House 1, photo 12 | exterior | exterior | 82% | right, close to the 80% limit |
| Uni, photo 1 | other | other (21% outside; under 20% needed) | not sure | right, but only because "not sure" is shown as "other" |
| Uni, photo 2 | other | other | 99% | right |
| Uni, photo 3 | other | other | 78% | right |
| Uni, photo 4 | exterior | exterior | 100% | right |
| Uni, photo 5 | exterior | exterior | 97% | right |

14 right, 1 wrong, 2 no answer (v3: 11 right). Neither version calls an indoor photo outdoors, and
the finished photos are byte-identical with both. House 1 photos 6 and 8 are close calls: on the
finished files, after contrast and colour, their answers swap.

**Match** (25 December 2026): the colour target was always empty, because a list that can be
read only once was read three times, so only brightness was matched. Fixed. Mean colour distance
between the nine house 1 interiors: 3.80 before Match, 3.73 with the bug, 1.16 now.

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

### Covered lens (27 Dec)

Check warns when a large, smooth, dark area with a soft outline touches the edge of a sharp photo. It only warns; the photo is still processed.

**Tuned on** 600 public photos (ADE20K, Indoor-67 and HDRsoft, 650 px or larger), 384 others with a made-up cover added, and our 17. **Scored on** the 1,294 public photos kept aside:

| Test | Result |
|---|---|
| Public photos with nothing over the lens | 4 of 1,294 warn (0.31%): a dark bedside cabinet and bed frame, a dark table edge, a tree shadow on a road, a bed frame. All four looked at: nothing covers the lens |
| The same photos darkened to a fifth, as a stand-in for night | 8 of 1,294 warn (0.62%) |
| Made-up covers, right edge named | 334 of 475 (70%): dark 204 of 237 (86%), skin-coloured 130 of 238 (55%) |
| By edge | top 88%, left 65%, right 65%, bottom 63% |
| By depth into the photo | 10%: 72%, 18%: 70%, 30%: 69% |
| Our 17 photos, middle exposure | only house 1 photo 5 warns ("bottom"), and a hand really is there |

Made-up covers are blurred ovals in 2 widths, 3 depths and 2 colours, with a blur of 4 to 14 px at 1024 px. They are not real fingers, and photo 5 was also used for tuning, so the fair test is new photos with a real finger in them.

**Finished photos unchanged:** the app made all 17 photos with and without the check, and all 38 files are byte-identical. For this both ran on one processor thread with the same free memory reported: in normal use the app's output differs very slightly from run to run (tile size follows the free memory, and threads add up in a different order), with or without this check.

### Sky messages and rooms set to Exterior (27 Dec, demo-5)

- **Uni photo 4, all eight skies previewed:** Scattered Cumulus, Golden Hour, Overcast, Morning Cirrus and Pastel Dawn
  work; Clear Midday, Dramatic Sunset and Blue Hour are refused (pale edge around the trees). After a refusal the photo is
  back on screen, never the sky tried before.
- **Uni photo 1 (a room, 21% outside) set to Exterior:** no file changes, and none after setting it back. A sky that an
  earlier version put on its ceiling goes when the scene is set back: the finished photo is then byte-identical to before
  (the web copy is made again from the saved JPEG, so its bytes differ). **Try window sky** with all eight skies: all four
  panes with sky change, 0 pixels change outside them.
- **House 1 photo 11 (60% outside) set to Exterior:** its sky is still replaced.
- **No black window:** three web copies made by a program without a console, as the desktop shortcut starts the app:
  6 console windows appeared with demo-4, 0 now.
- **Finished photos unchanged:** house 1 photo 10 and uni photo 5, one processor thread and the same free memory
  reported: all 6 files byte-identical to demo-4.

### Night look and three evening and night skies (27 Dec, demo-6)

Each sky previewed in the app at full strength and saved full size. Night look is off for Evening Glow unless you turn it on.

| Photo | Evening Glow | Starry Night | Dark Night |
|---|---|---|---|
| House 1 photo 11 (set to Exterior) | works | works | works |
| House 1 photo 12 | works | works | works |
| Uni photo 4 (trees) | refused; works with Night look on | works; refused at 50% Darkness | works |
| Uni photo 5 | works | works | works |

- **Roof edges:** looked at in full size. Dark Night first left a thin pale line on uni photo 5's metal roof, a trace of the old
  bright sky. Night look now evens out the last pixels of the house beside the new sky, and the line is gone. Edge pixels
  clearly brighter than both sides (over 35 grey levels): 4.4% before, 0.3% after.
- **Compared with the reference picture** (house 1): same darkness and colour by eye, and the sky levels are close.
- **Old eight skies unchanged:** 4 photos x 8 skies at full size give the same picture, byte for byte, or the same refusal as demo-5.

### The specific scene type (27 Dec, demo-7)

One small layer on SceneSense v4's frozen network, only shown on screen. Taught on 5,200 Places365 validation photos
(research use only; credit in [README.md](README.md)). The limit was 1,500 photos per type, but this computer has only 100
per Places365 category, so the types have 100 to 800. Tested as the app shows it: at least 60% sure and fitting the main type.

- **Places365:** five rounds; each photo is judged by a layer taught without it and without its near-copies.
- **Other collections:** 7,566 ADE20K and Indoor-67 photos, never used for this layer. 15 near-copies of its training photos
  (cosine 0.95 or more, as for v4) are left out.
- The photos in `eval/scenesense_left_out.txt` are not scored in either.

| Type | Photos | Right | Wrong | No answer | Right, of the answered |
|---|---|---|---|---|---|
| Bedroom | 2,075 | 1,494 | 51 | 530 | 97% |
| Living room | 1,072 | 439 | 63 | 570 | 87% |
| Dining room | 514 | 276 | 19 | 219 | 94% |
| Kitchen | 995 | 641 | 31 | 323 | 95% |
| Bathroom | 577 | 448 | 5 | 124 | 99% |
| Office | 511 | 339 | 17 | 155 | 95% |
| Corridor | 556 | 424 | 7 | 125 | 98% |
| Stairs | 323 | 253 | 7 | 63 | 97% |
| Classroom | 349 | 247 | 6 | 96 | 98% |
| House front | 711 | 481 | 38 | 192 | 93% |
| Garden | 871 | 692 | 33 | 146 | 95% |
| Balcony | 197 | 91 | 14 | 92 | 87% |
| Pool | 119 | 102 | 0 | 17 | 100% |

**No type is below 70%, so none was removed.** On Places365 alone the lowest is living room, 84.5%.

- **Most common mix-ups:** living room called bedroom 52, garden called house front 32, bedroom called living room 28,
  kitchen called dining room 18, house front called garden 17.
- **Places that are none of the types** (a street, a pantry, a lobby; 3,830 photos): 462 (12%) still got a type, most often
  garden 92, house front 84, living room 72. So a name on the screen is less sure than the table says: of the photos *called*
  balcony 66% really are one, classroom 78%, living room 79%, house front 80%, the others 84% or more. That share depends on
  how many such places are in the test.
- **Limits of the test:** v4's own main type, which filters these answers, did learn from part of these photos. Only
  the photos of the earlier v4 test were compared with the 1.8 million photos the ResNet18 learned from. Both can make the numbers a little
  too good.

**Our 17 photos**, as the app answers (best guess in brackets when it stays silent; 60% needed):

| Photo | Main type | Specific type shown | |
|---|---|---|---|
| House 1, photo 1 | bedroom-living 99% | Living room 88% | right |
| House 1, photo 2 | bedroom-living 90% | none (living room 47%) | |
| House 1, photo 3 | bedroom-living 74% | none (balcony 44%) | |
| House 1, photo 4 | bedroom-living 99% | Bedroom 97% | right |
| House 1, photo 5 | bedroom-living 96% | none (bedroom 53%) | |
| House 1, photo 6 | bedroom-living 69% | none (living room 40%) | |
| House 1, photo 7 | other 85% | none (living room 32%) | |
| House 1, photo 8 | not sure | none (living room 48%) | |
| House 1, photo 9 | kitchen 95% | Kitchen 85%, not repeated on screen | right |
| House 1, photo 10 | exterior 99% | none (garden 49%) | |
| House 1, photo 11 | not sure | none (house front 13%) | |
| House 1, photo 12 | exterior 82% | none (house front 28%) | |
| Uni, photo 1 | not sure | none: "balcony" 70% does not fit an indoor photo | |
| Uni, photo 2 | other 99% | Corridor 94% | right |
| Uni, photo 3 | other 78% | none (classroom 32%) | |
| Uni, photo 4 | exterior 100% | none (garden 33%) | |
| Uni, photo 5 | exterior 97% | none (balcony 38%) | |

4 right, 0 wrong, 13 without an answer: on our own photos it is right but mostly silent.

**Finished photos unchanged:** the app made all 17 photos with demo-6 and with this version, on one processor thread and with the
same free memory reported: all 38 files are byte-identical.

### Room Light (28 Dec, demo-8)

The real app without a visible screen, on six photos it had just finished (about 2200 x 3950 px). One bulb was dragged to four places in
each with mouse events, then saved. Laptop with an RTX 5060.

| Photo | Finding the depth | One frame: median / 95% / slowest | Saving at full size | By eye, full size |
|---|---|---|---|---|
| House 1, photo 1 | 5.3 s (first use loads the graphics card) | 22 / 26 / 31 ms | 1.0 s | good |
| House 1, photo 2 | 0.6 s | 24 / 28 / 36 ms | 0.6 s | good; the window beside the bulb is a little paler |
| House 1, photo 4 | 0.8 s | 23 / 29 / 32 ms | 1.2 s | good |
| House 1, photo 8 | 0.9 s | 23 / 30 / 57 ms | 0.7 s | good |
| Uni, photo 2 | 0.8 s | 23 / 40 / 132 ms | 0.6 s | good; the far end, already bright, is a little paler |
| Uni, photo 3 | 1.0 s | 28 / 31 / 87 ms | 0.7 s | good |

- **Settings:** Strength 25 to 38%, Size 25 to 30%. Without a graphics card the depth took 2.1 s.
- **Looked for:** glow over furniture edges, blocks, stripes, strong noise, burnt areas; none found. The share of pixels at 250 or more in all
  three colours did not grow in any photo.
- **Too strong:** at 38 to 62% the window view in house 1 photo 2 and the far end of uni photo 2 turned pale and lost detail.
- **Darken room 80% with a warm bulb on the lamp** (house 1 photo 4): a believable evening room, no stripes. The lamp's glass, burnt
  white in the photo, becomes a flat greyish pink instead of glowing.
- **Internet blocked for the app:** opens, finds the depth and saves as before.
- **Finished photos unchanged:** all 17 photos made with demo-7 and with this version, one processor thread and the same free memory
  reported: all 38 files are byte-identical.

### Display fixes (28 Dec, demo-9)

The real window at full screen (1707 x 1044) and at 1366 x 700, on copies of finished shoots.

- **All nine module pages** for house 1 photos 1, 5, 11 and 12 and uni photos 1 and 5, at both sizes: 108 pictures looked at, and a
  check of every control's position. Nothing overlaps; some long captions are shortened with "…" at 1366 x 700.
- **Pop-ups:** a refused sky, a saved version, a photo that can't be read and a failed Room Light save. Each one was between the photo list and the
  right panel, above the photo labels, and its text was not repeated under the photos. The refused sky (uni photo 4, Clear Midday) was
  run without a visible screen.
- **Sky background:** follows a sky preview, a window sky preview (uni photo 1) and the finished photo's own sky, not the sky chosen in
  the grid; plain otherwise.
- **Room Light** opens from the **Light** tool and from the menu, with the first bulb at 30%.
- **Finished photos unchanged:** house 1 photo 11 and uni photo 5 made with demo-8 and with this version, one processor thread and the
  same free memory reported: all 5 files are byte-identical.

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

### AeroSwap on public house exteriors (15 Dec)

30 random Places365 exteriors (13 house-related categories, seed 2026; AeroSwap never trained on Places365). 2 were 3D renderings and were dropped. Draft masks came from simple rules (`eval/draft_sky_masks.py`: smooth, bright, bluish or pale, touching the top edge; no trained network). **Every draft was then checked by an AI assistant (Claude), not painted by a person**, and Arham was asked to approve the result sheet. 13 masks were kept (7 with sky, 6 without); 15 photos where the sky could not be marked reliably (pale sky through bare branches, tiny patches, a night shot) were set aside, **so the hardest cases are missing and the numbers below are on the kind side.**

| | Sky IoU | Boundary IoU | mIoU |
|---|---|---|---|
| **AeroSwap v2** (default) | **0.74** | **0.44** | 0.85 |
| AeroSwap v1 (SkyFinder) | 0.30 | 0.18 | 0.51 |
| Brightness baseline | 0.28 | 0.12 | 0.50 |

**What the app does** (SceneSense + AeroSwap's safety rules): of the 7 photos with sky, 5 replaced and 2 left alone (sky in a corner, 4.8% found; sky between tall buildings, 2.7% found); of the 6 without sky, **0 replaced**, although v2's mask marked 4–12% "sky" on 4 of them (stopped by "sky does not reach the top edge", "SceneSense not sure it's outdoors" and "mask is unsure").

Decision: the AeroSwap v3 Colab run (haze, softer edges) is not started; both misses were small, broken-up skies, not haze. Wait for the new house shoots.

### ToneSync on a real shoot (16 Dec)

`python -m eval.tonesync_check "data/shoots/house 1/raw" data/tone_check/house1 --half-size`: photos made as the app makes them, grouped as the app groups them (SceneSense; unsure left alone), measured with yardsticks ToneSync does not use (its own are median L of unclipped pixels and the near-neutral a/b cluster). Colour differences use CIEDE2000, checked against Sharma, Wu & Dalal (2005), pair 1 (2.0425).

House 1 interiors, 9 photos. First version: 5 corrected, 4 skipped as beyond the 12-unit brightness cap (needed +23, +18.5, −13.4, −13.9). Capped move (same day, output `data/tone_check/house1_v2`): all 9 corrected; 02 and 09 moved the capped +12, the two needing −13 fit under the cap after the 70% step.

| Spread across the 9 photos (smaller = more alike) | Before | Skip over cap | Capped move |
|---|---|---|---|
| Grey-world colour cast (mean distance to group) | 1.49 | 0.73 (−51%) | 0.78 (−47%) |
| CIEDE2000 between photos' mean colours (mean of pairs) | 10.5 | 9.1 (−13%) | **2.6 (−75%)** |
| Mean L / 25th pct / 75th pct (std) | 8.9 / 11.7 / 9.1 | 8.3 / 11.1 / 8.2 | **1.9 / 5.2 / 1.6** (−79 / −56 / −83%) |

No harm found: contrast (std of L) 22.0 → 22.1, clipped pixels 0.33% → 0.33%. Largest change to one photo ΔE00 9.2 (photo 02, +12 L; mean 5.4, was 6.0 / 1.7). Checked by eye: the brightened wood-ceiling room and kitchen look natural, nothing washed out.

**Groups of 2, tried and dropped.** House 1's only pair (exteriors: a garden view and a photo that is mostly sky over rooftops) was matched with a 2-photo minimum. By ToneSync's own measure the pair got closer (median-L gap 11 → 3.5), but by whole-image brightness it moved apart (spread 2.1 → 5.3, ΔE00 4.2 → 10.3): photo 12's median ignores its 20% near-black foreground. By eye the sky got gloomier and the garden no better. With two photos there is no majority to say which one is off, so the minimum stays 3. Uni groups (2 each) are therefore still not matched. These are development photos; the new houses are the fair test.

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
