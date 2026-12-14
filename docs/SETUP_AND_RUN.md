# Setup and running

## Install (Windows)

```powershell
py -3.14 -m venv venv          # 3.13 also works; the team laptop uses 3.13.3
venv\Scripts\activate
pip install -r requirements.txt
```

Recommended: install **ExifTool**, which DataShield uses to copy camera details (never GPS)
into web copies:

```powershell
winget install --id OliverBetz.ExifTool -e
```

Then open a new terminal (and restart VS Code) so it is found on PATH; `exiftool -ver`
should print a version. Without it, web copies carry no camera metadata and the 2 GPS
tests are skipped.

Create a `data\` folder yourself: it is gitignored, so it isn't in a fresh clone.

## Desktop app

```powershell
python main.py
```

The window has three columns: **Source and Brackets** on the left, the **Before/After**
photos in the middle, and the **Processing** switches and **Adjustments** sliders on the right.

1. Click the **Input folder** card (or press Ctrl+O) and pick the folder with the RAW files,
   or drag the folder (or any photo in it) from File Explorer onto the card. The card then
   shows the folder's name, its full location and how many RAW, TIFF and JPEG files it holds.
   The **Output folder** card below it is filled in for you (a `fused` folder inside the
   input folder); click it or drop another folder on it to change it. The small arrow
   button on each card opens that folder in File Explorer.
   The list shows each bracket with a status tag (Ready, Working, Done, Failed) and any
   warnings. Hover a row to read its full text.
2. Turn on the steps you want on the right (half size, align, straighten, replace skies,
   web export, match tone). Each switch has a one-line explanation under it.
3. Press **Process** (top right). It turns into a red **Cancel** while it runs. Each row shows
   what each step did, or why it skipped.
   The right panel switches to the **Pipeline** tab: a live timeline of the ten steps the
   bracket goes through (IronCore memory check, ChromaRaw, LumaMerge align and merge,
   TrueVertical, contrast and save, SceneSense, AeroSwap, DataShield, ToneSync), each with
   its result and time. Each bracket row also gets a strip of ten segments and a line naming
   the step running now. Click any bracket to see its steps; **Follow live** jumps back to the
   one being processed. **Settings** switches back to the options.
   At the top of the Pipeline tab is a picture of that bracket (its middle exposure) with
   a **NOW PROCESSING** tag while it is the one being worked on, so you can see which photo
   is in the pipeline. For RAW files the picture is the preview the camera stored inside the
   file, so it appears at once and does not slow the run down.
4. Click **Compare** on a finished bracket's row (or the **Compare** button under the photos)
   to open the comparison popup: before and after in the same frame, split by a line that
   follows the mouse: the single middle exposure to the left of the line, the processed
   photo to the right. No click is needed; the ← → keys (Shift for bigger steps), Home and
   End move it too. Esc, **Close** or a click outside the popup closes it. The result is
   rotated and cropped by straightening and lined up to a different frame by the merge, so
   the popup first lines the before photo up with it ("Lining up the two photos…", under a
   second; instant when reopened) and edges then continue straight across the line. The
   note under the photo says how many matching points it used. If the two can't be matched
   reliably (a blank wall, say), each photo is shown whole at its own size, never zoomed,
   and the note says so. This only changes what the popup shows, not the saved photo.
   Clicking a finished bracket also shows Before and After side by side. The **Preview sky**, **Use my own
   sky…**, **Save sky version…** and **Back to photo** buttons under the photos work on that photo.

The look (colours, fonts) is in `ui/style.py`; the buttons, tabs, switches, list rows,
picture card and icons are drawn in `ui/widgets.py`; the animation timings are in
`ui/motion.py`. The colours are warm near-black with one gold accent (dark text on it); the
shapes, type and motion follow governex.vercel.app: pill-shaped buttons, rounded cards and
small condensed uppercase labels. The large surfaces stay dark and close to neutral so the
photos' own colours are judged fairly.

Fonts: Plus Jakarta Sans (text and headings) and Archivo Narrow (small uppercase labels),
both from Google Fonts under the SIL Open Font License. They ship in `ui/assets/fonts/` with
their licence files and are loaded when the app starts, so nothing needs installing. If the
files are missing, the app falls back to Windows' Segoe UI Variable and Bahnschrift.

Small movements show what reacts to the mouse: buttons lift 2 px on hover (the arrow on
Process slides a little), folder cards rise 3 px, list rows fade in on hover, the
Settings/Pipeline pill slides, a new photo cross-fades in, a step's tick pops when it
finishes, and a notice in the bottom-right corner says how a run went. Turning off
**Animation effects** in Windows (Settings > Accessibility > Visual effects) turns all of
them off; so does setting `ESTATELENS_REDUCED_MOTION=1`.

## Batch tool (IronCore)

```powershell
python -m core.scheduler data\shoots\house1\raw data\shoots\house1\out --half-size
```

- Run the same command without folders (`python -m core.scheduler`) to resume after a shutdown.
- Useful options: `--no-align` (tripod), `--no-sky`, `--no-web`, `--tone-sync`, `--frames-per-bracket 5`.
- `python -m core.scheduler --help` lists everything.

## Tests

```powershell
python -m unittest discover -s tests
```

Takes about 4 minutes. Expected: all pass, 1 expected
failure (2 more are skipped if ExifTool isn't installed) (deliberate, see [TESTING.md](TESTING.md)). Tests that need local photos skip
themselves when the photos aren't there.

## Retraining SceneSense

The datasets live under `data\` (downloaded locally, never committed):

```powershell
# once: Places365 validation photos (data\datasets\places365: val_256.tar and
# filelist_places365-standard.tar from data.csail.mit.edu) and the house-room folders of
# MIT Indoor-67 (data\datasets\indoor67: Images\<room>\ and TestImages.txt)
python -m models.prepare_places data\datasets\places365
python -m models.prepare_indoor67 data\datasets\indoor67

# how v3 was made: v2 (both layers, ADE20K + Places365), then a new room layer on house rooms
python -m models.train_scenesense data\ade_subset data\datasets\places365\prepared --save --out data\scenesense_v2\scenesense_v2.pt
python -m models.train_scenesense data\ade_subset data\datasets\places365\prepared data\datasets\indoor67\prepared --base data\scenesense_v2\scenesense_v2.pt --save --out data\scenesense_v3\scenesense_v3.pt

# score any versions on photos none of them trained on (leaked duplicates are left out)
python -m eval.scenesense_eval models\checkpoints\scenesense_v1.pt models\checkpoints\scenesense_v3.pt
```

`--out` is required, so a run can't overwrite the app's weights by accident; a new version
goes into `models\checkpoints\` only after it has been scored. The frozen network's answers
are cached per folder (`scenesense_embeddings.npz`), so a second run takes minutes instead of
half an hour. AeroSwap training is described in `models/checkpoints/README.md` (it needs a
GPU, so Colab was used).

## What is never committed

- `data/` (photos, datasets, outputs, databases). Photos contain GPS and sometimes people.
- Image files anywhere except `ui/assets/` and `eval/figures/`.
- Model weights only on purpose: the three in `models/checkpoints/` are committed deliberately so the app works after cloning.
