# The nine modules

Each photo passes through the modules in this order:

```
RAW files ─► ChromaRaw ─► LumaMerge ─► TrueVertical ─► SceneSense ─► AeroSwap ─► ToneSync ─► DataShield ─► web JPEG
             (read,        (align,      (straighten)    (inside or    (replace    (same look   (resize,
              group)        merge)                       outside?)     sky)        per shoot)   strip GPS)

IronCore runs the whole chain as a queue that survives a shutdown.
EchoLearn remembers how the user moves the sliders and adjusts the defaults.
```

**Design rule for every module: fail safe.** When a module is not sure, it leaves the
photo as it was and writes the reason in the row note, instead of guessing. The original
outputs are always kept (`*_nosky.jpg`, `*_untoned.jpg`).

---

## 1. ChromaRaw: reading and grouping RAW files
**Code:** `core/prototype.py` (to move to `processing/chromaraw.py`)

- Reads RAW (`.cr2 .nef .arw .dng .orf .srw`), plus JPEG and TIFF.
- Groups files into brackets using the capture time (to the sub-second), the camera's exposure-compensation pattern and the lens. A repeated exposure starts a new bracket.
- If a RAW and a JPEG of the same shot both exist, the RAW is used.
- **Leaves out frames from a second lens** (phones sometimes switch to the ultrawide for the dark frame) and warns: "⚠ 1 exposure left out: taken with another lens".
- Files without timestamps: the user sets frames per bracket.
- **Not supported:** `.cr3 .raf .rw2 .heic`.

## 2. LumaMerge: aligning and merging the bracket
**Code:** alignment and de-ghosting in `processing/lumamerge.py`; merging still in `core/prototype.py`

- **Alignment** (new): hand-held shots move between frames. For each frame it tries three methods (feature matching with SIFT, OpenCV AlignMTB, and no movement) and keeps the one whose edges line up best with the middle frame. The score is independent of how each method works. A movement that a hand-held camera can't physically make (for example more than 6° of rotation) is rejected. The result is cropped to the area all frames share.
- If it still isn't sure the frames line up, the row says "⚠ may not line up: check for double edges".
- **De-ghosting** (new, on by default, `DEGHOST`): finds where each frame shows something the middle frame doesn't, and there replaces that frame with what the middle frame predicts at its brightness. The prediction uses a brightness curve learned by matching the two frames' brightness distributions (no pixel needs to line up). Differences are compared on the middle frame's brightness scale and per colour; clipped pixels count as no evidence; the threshold is 5 × the noise, measured in each picture on its own (Immerkær's method), and at least 18 levels; specks are removed and the edges feathered. A frame where more than 25% changed is left alone with "⚠ … frames changed too much to de-ghost". The middle frame and every unchanged pixel are never touched. Runs inside `prepare_frames()`, so the app and the batch tool both use it.
- **Merging:** Mertens exposure fusion (with only two exposures left, a merge that turns dark parts black is made again with a calculated middle exposure, and the bright frame sets how dark the shadows may get), then gentle local contrast (CLAHE) and +10% saturation.
- **Limits:** de-ghosted areas are a little noisier (only one exposure's information); strong parallax is only partly fixed; dark rooms stay fairly dark unless **Brighten dark rooms** (Colour, off by default) is on. It lifts only rooms, by SceneSense's answer or the scene you corrected, and makes noise in the shadows a little stronger.

## 3. TrueVertical: straightening vertical lines
**Code:** `core/truevertical.py`

- Finds near-vertical lines (door frames, wall edges), estimates how much the camera was tilted, and warps the image so they become vertical.
- **Focal length** (new): read from EXIF (`FocalLengthIn35mmFilm`) and turned into pixels with the 35 mm diagonal (43.27 mm); a 16:9 photo counts as a crop of a 4:3 sensor. Without it the tilt in degrees is wrong (a 15° tilt read as 13°) and the 15° limit lets through up to ~17°. Photos without the tag use the old guess, 0.6 × the long side.
- **Stability check** (new, `STABILITY_CHECK`): the estimate is repeated on three slightly altered copies (½-pixel shift, 95% size, light blur); the correction is applied only if all of them get one within 1° (`AGREE_DEG`), otherwise "unstable: …". About 4× the time of one estimate (0.1–0.3 s each at half size).
- Declines when: the photo is already straight, there are too few lines, the correction would be over 15°, it would crop too much, it would make the lines *less* vertical, or it is unstable.
- **Limits:** photos with few straight lines are often left uncorrected; the 15° limit came from a small set of photos. The 1° agreement limit was set to twice the 0.5° target before measuring, not tuned.

## 4. SceneSense: inside or outside, and which room
**Code:** `processing/scenesense.py`, network in `models/scenesense_net.py`, weights `models/checkpoints/scenesense_v4.pt` (default since 25 Dec 2026; `scenesense_v3.pt` answers if it can't be used)

- A **pretrained image network** (ResNet18, trained on Places365, a dataset of places) turns the photo into 512 numbers describing what's in it. This part is **frozen**, not retrained. Two small layers on top were trained to answer "outdoors?" and "kitchen / bathroom / bedroom-living / other?".
- **A more specific type, only shown on screen** (27 Dec 2026): a third small layer on the same 512 numbers (`models/checkpoints/scenesense_detail_v1.pt`, taught by `models/train_scene_detail.py`) names bedroom, living room, dining room, kitchen, bathroom, office, corridor, stairs, classroom, house front, garden, balcony or pool. The Scene page shows it beside the main type, for example "Bedroom / living · Bedroom 92%", if it is at least 60% sure and fits the main type. It never changes a photo or a setting: Sky, Colour, Match and EchoLearn use the main type only.
- **v4** (current): v3's recipe on a network that learned places instead of objects. On photos neither trained on, room type is right on 405 of 457 instead of 321, and inside/outside on 2,622 of 2,705 instead of 2,536. It mostly gives more answers; that it makes fewer mistakes (rooms 2 instead of 9, inside/outside 27 instead of 34) is not proven.
- **v3** (an ImageNet MobileNetV3-Small): the inside/outside layer was trained on 2,236 ADE20K + 4,480 Places365 photos; the room layer on 7,122 photos of **house rooms only** (ADE20K, Places365, MIT Indoor-67; offices, shops, classrooms left out). v1 used ADE20K alone.
- Compared with v1 on photos neither trained on: inside/outside mistakes on Places365 fell from 57 to 34 (a real difference, p = 0.0002); room type about the same (182 vs 176 right of 279, 6 vs 10 wrong; p = 0.42, not a proven difference); identical answers on our 17 brackets. Details in [TESTING.md](TESTING.md).
- Answers only when confident: "inside" or "outside" needs ≥ 80% probability; a room name needs ≥ 60%. Otherwise it says **unsure** / **other**.
- Missing or broken weights mean "unsure", never "outside".
- **Limits:** about 1 in 9 room photos still gets "other" (v3: about 1 in 4).
- Retrain: see [SETUP_AND_RUN.md](SETUP_AND_RUN.md) ("Retraining SceneSense"); always save to a new file with `--out`.

## 5. AeroSwap: sky replacement
**Code:** `processing/aeroswap.py`, model `models/aeroswap.py`, weights `models/checkpoints/aeroswap_ade_v2.pt`

- A segmentation network marks which pixels are sky, then the sky is replaced (Morning Cirrus by default). At leaves and rooflines each pixel's old sky light is exchanged for the new sky's in linear light (`processing/sky_blend.py`), so dark leaves stay dark and no pale rim is left. The new sky gets the photo's own blur and noise. Windows and other separate patches of "sky" are left alone.
- Runs only when **SceneSense is confident it's outside**, the sky covers 3–90% of the image and reaches the top edge, and the sky is not too dark (night, dusk and sunset photos keep their real sky; only a blue-hour sky can be chosen for them, by hand; nearly black photos are offered no sky). Where the mask is unsure around trees, the result is tried and kept only if it has no halo.
- Warns, without blocking, when a strong sun or sunset sky is put on a photo with flat grey light.
- Your own `.jpg`/`.png` skies can be added to `assets/skies/`; put `blue-hour`, `sunset`, `golden` or `overcast` in the file name to set the type.
- Keeps the untouched version as `*_nosky.jpg`.
- **Try window sky** (`processing/window_sky.py`, a button on the Sky page for indoor photos): a preview, never run by itself; only *Save version* writes a (new) file. The darkest RAW exposure shows where daylight comes in, AeroSwap must agree that it is sky, and only that glass changes. It refuses when less than 3% of the photo is sky, or without a dark RAW. A thin pale rim can stay around trees seen through dusty glass.
- **Limits:** skies behind trees or in haze are often missed (left alone).

### Extra tool: Room Light
**Code:** `processing/room_light.py` (the light), `models/depth_net.py` and `models/depth_anything/` (the depth), `ui/room_light.py` (the window), weights `models/checkpoints/depth_anything_v2_small.pt`

- Not one of the nine modules and never run by itself: **Modules > Room Light (AI)** opens it for one finished photo. The user drags up to three light bulbs around; only **Save version** writes a (new) file.
- **Depth:** the network Depth Anything V2 Small estimates how near each part of the photo is, once per photo, on the GPU if there is one. It needs no internet. From the depth comes the direction each surface faces, smoothed without crossing edges in the photo.
- **Light:** each bulb adds photo colour × bulb colour × strength × facing × falloff, in linear light. The total gain stays under 4 times, and bright parts roll off softly below white.
- **Darken room** uses the factors of Night look (`aeroswap.night_factors`), without rounding to whole values in between, which would show as steps after the bulbs brighten them.
- Without bulbs and with Darken room at 0 the output equals the input exactly.
- **Limits:** no shadows, no reflections, and the depth is an estimate. Light also falls on windows and screens, which a real lamp would hardly change; a strong bulb makes them pale. A lamp that was burnt white in the photo turns into a flat greyish patch when the room is darkened.

## 6. ToneSync: same look across a shoot
**Code:** `processing/tonesync.py`

- Optional ("Match tone", off by default). Measures the brightness and colour of every photo in the shoot and moves each one 70% of the way toward the group's average.
- Interiors and exteriors are matched separately; photos SceneSense is unsure about are left out of matching.
- Needs at least 3 photos in a group (with 2 there is no majority to tell which photo is off; tried and dropped on 16 Dec).
- No photo is changed by more than 12 lightness units or 8 colour units. A photo further from the group is moved that safe maximum toward it, and its row says "tone matched partly (capped)". Until 16 Dec such photos were skipped.
- Keeps the version before as `*_untoned.jpg`; running it twice gives the same result.
- **Measured (16 Dec, house 1 interiors, 9 photos):** with the capped move, all 9 corrected; the colour difference between photos (CIEDE2000) drops 75% and the brightness spread 79%, with contrast and clipping unchanged. (When over-cap photos were skipped: 5 of 9 corrected, −13% and about −7%.) Groups of fewer than 3, common for exteriors on small shoots, are not matched.

## 7. EchoLearn: learning the user's slider preferences
**Code:** `core/echolearn.py`

- Each time the user releases a slider, it stores how far they moved it from the automatic value, per room type.
- After 5 adjustments for a room type, the defaults for that room type shift by a running average of those moves.
- **Limits:** depends on SceneSense room labels; never tested with a real user over time.

## 8. IronCore: batch queue that resumes
**Code:** `core/scheduler.py`

- Puts every bracket into a SQLite job queue (`data/estatelens.db`). If the laptop switches off, running it again continues from the unfinished job.
- Records the outcome of every step (sky, web, memory fallback, tone, warnings) for each job.
- Gives the same images as the desktop app.
- The **memory guard** (`core/memory_guard.py`) tries whole-image fusion first. When memory is low it chooses the largest full-resolution tile that fits, with 256 px overlap and a 1/8-scale guide. If even the smallest tile is too large, the bracket fails with a retry message. Half size is an explicit quick-preview option, off by default.
- In the app, `core/preflight.py` checks before a run that the output folder can be written to and has enough free space. A write error during the run stops it with one reason.

## 9. DataShield: web export and privacy
**Code:** `processing/datashield.py`

- Writes `web/*_web.jpg`: at most 2048 px, JPEG quality 85.
- Copies only an allowed list of camera tags (make, model, lens, exposure, date…) using ExifTool, never GPS unless asked.
- Then scans the output itself for any location data (EXIF GPS, XMP, other blocks); if any is found it writes a bare JPEG with no metadata.
- **Verified by tests (10 Dec 2026, ExifTool 13.66):** the two GPS tests pass: fake GPS put into a test photo is gone from the web copy while the camera details stay, and with "keep GPS" on the GPS stays (so the removal really comes from the stripping step). **Real photo (15 Dec):** a Pixel 8 DNG with 16 location tags gave a web copy with 0 (checked with ExifTool, exifread and DataShield's own scan); make, model, lens, exposure and date kept; with "keep GPS" the 16 come back.
- ExifTool can't open Windows paths with Urdu characters, so for those it works on copies in a plain-ASCII temp folder (`C:\EstateLensTmp` if the user's own temp path isn't ASCII; deleted afterwards).
- Without ExifTool the export still works, but the web copy has no metadata at all (safe, but camera details are lost).
