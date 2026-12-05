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
- **Leaves out frames from a second lens** (phones sometimes switch to the ultrawide for the dark frame) and warns: "⚠ N frame(s) from another lens left out".
- Files without timestamps: the user sets frames per bracket.
- **Not supported:** `.cr3 .raf .rw2 .heic`.

## 2. LumaMerge: aligning and merging the bracket
**Code:** alignment in `processing/lumamerge.py`; merging still in `core/prototype.py`

- **Alignment** (new): hand-held shots move between frames. For each frame it tries three methods (feature matching with SIFT, OpenCV AlignMTB, and no movement) and keeps the one whose edges line up best with the middle frame. The score is independent of how each method works. A movement that a hand-held camera can't physically make (for example more than 6° of rotation) is rejected. The result is cropped to the area all frames share.
- If it still isn't sure the frames line up, the row says "⚠ may not line up: check for double edges".
- **Merging:** Mertens exposure fusion, then gentle local contrast (CLAHE) and +10% saturation.
- **Limits:** no de-ghosting (moving people or curtains leave ghosts); strong parallax can't be fixed; dark rooms stay fairly dark (a brightening step exists but is off).

## 3. TrueVertical: straightening vertical lines
**Code:** `core/truevertical.py`

- Finds near-vertical lines (door frames, wall edges), estimates how much the camera was tilted, and warps the image so they become vertical.
- Declines when: the photo is already straight, there are too few lines, the correction would be over 15°, it would crop too much, or it would make the lines *less* vertical.
- **Limits:** numerically fragile on cluttered scenes; the 15° limit and the focal-length guess (0.6 × long side) came from a small set of photos.

## 4. SceneSense: inside or outside, and which room
**Code:** `processing/scenesense.py`, network in `models/scenesense_net.py`, weights `models/checkpoints/scenesense_v1.pt`

- A **pretrained image network** (MobileNetV3-Small, trained on ImageNet) turns the photo into 576 numbers describing what's in it. This part is **frozen**, not retrained. Two small layers on top were trained to answer "outdoors?" and "kitchen / bathroom / bedroom-living / other?".
- Trained on 2,236 labelled ADE20K photos; tested once on 335 photos kept aside (see [TESTING.md](TESTING.md)).
- Answers only when confident: "inside" or "outside" needs ≥ 80% probability; a room name needs ≥ 60%. Otherwise it says **unsure** / **other**.
- Missing or broken weights mean "unsure", never "outside".
- Retrain: `python -m models.train_scenesense data/ade_subset --save`.

## 5. AeroSwap: sky replacement
**Code:** `processing/aeroswap.py`, model `models/aeroswap.py`, weights `models/checkpoints/aeroswap_ade_v2.pt`

- A segmentation network marks which pixels are sky, then the sky is replaced with a clear blue one, blended at the edges.
- Runs only when **SceneSense is confident it's outside**, the sky covers 3–90% of the image and reaches the top edge, and the sky is not too dark (night or dusk photos are left alone).
- Keeps the untouched version as `*_nosky.jpg`.
- **Limits:** skies behind trees or in haze are often missed (left alone).

## 6. ToneSync: same look across a shoot
**Code:** `processing/tonesync.py`

- Optional ("Match tone", off by default). Measures the brightness and colour of every photo in the shoot and moves each one 70% of the way toward the group's average.
- Interiors and exteriors are matched separately; photos SceneSense is unsure about are left out of matching.
- Needs at least 3 photos in a group; skips any photo that would need a change larger than 12 lightness units.
- Keeps the version before as `*_untoned.jpg`; running it twice gives the same result.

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
- The **memory guard** (`core/memory_guard.py`) switches a bracket to half size when full size won't fit in free memory.

## 9. DataShield: web export and privacy
**Code:** `processing/datashield.py`

- Writes `web/*_web.jpg`: at most 2048 px, JPEG quality 85.
- Copies only an allowed list of camera tags (make, model, lens, exposure, date…) using ExifTool, never GPS unless asked.
- Then scans the output itself for any location data (EXIF GPS, XMP, other blocks); if any is found it writes a bare JPEG with no metadata.
- **Not yet verified end to end:** ExifTool isn't installed on the test laptop, so currently no metadata is copied at all. Two GPS tests run automatically once ExifTool is installed.
