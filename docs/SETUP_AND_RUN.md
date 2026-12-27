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

The window has a menu bar on top, the tools and the photo list on the left, the photos in the
middle, the nine modules at the bottom and the settings of the selected module on the right.

1. Press **Choose folder** (or Ctrl+O) and pick the folder with the RAW files, or drop the folder, or any
   photo in it, anywhere on the window. The start page also lists your last three shoots. Finished
   photos go in a `fused` folder inside it. **Settings > Folders…** shows both folders and changes
   them; **File** opens them in File Explorer and has **Close shoot**.
   The list says how each photo is doing: Ready, Waiting, the current step, Finished, **Needs a look**
   or Failed. Select a photo to read its warnings in full in the yellow box on the right.
2. The bar at the bottom shows the nine modules. Rest the mouse on one to read what it does; click it
   to see the photo before and after it, its settings and its result.
3. Press **Process all**. It turns into **Stop** while it runs. The view walks along with the photo
   being processed until you click another photo or turn off **Follow live** above the list. A green
   line under a module means it has finished for the photo on screen. A complete list of what is
   where is in `docs/ui/CONTROLS.md`.
   To change something by hand, select a photo and open Straighten, Colour or Export. Dragging
   shows a quick preview; the file is made again when you let go. **Auto** and **Reset** go back
   to what the app chose, **Copy to all photos** gives the values to the whole shoot. Your values are
   saved, and a finished shoot opens again with its photos marked Finished.
4. The tools on the left: **Zoom +**, **Zoom −**, **Fit** and **Move** (the mouse wheel and
   dragging work too); **Both** for two photos, **Slide** for one photo with a divider, **Result** for only
   the photo after the module; **Original** for the middle exposure beside the finished photo, in full
   resolution when zoomed.
   **Compare**, there or on a finished photo's picture in the list, opens both in one frame, split
   by a line that follows the mouse. The ← → keys (Shift for bigger steps), Home and End move it too;
   Esc closes it. The result is rotated and cropped by straightening, so the popup first lines the
   before photo up with it. If the two can't be matched reliably (a blank wall, say), each photo is
   shown whole, and the note says so. This only changes what the popup shows, not the saved photo.
   **Preview sky**, **Use my own…**, **Save version** and **Back to photo** are in the Sky module.

The look (colours, fonts) is in `ui/style.py`; the buttons, switches, photo list and
icons are drawn in `ui/widgets.py`, the module bar and right panel in `ui/steps.py`, the photos in
`ui/viewer.py`, the blurred background of the Sky and Scene pages in `ui/backdrop.py`, the places of all parts in `ui/work_page.py`; the animation timings are in
`ui/motion.py`. They follow `docs/ui/design/estatelens_final.html`: near-black ground, dark grey panels
with slightly rounded corners, white for what is selected, and a gradient only on the AI tag.

Font: Outfit, from Google Fonts under the SIL Open Font License. It ships in
`ui/assets/fonts/` with its licence, the module and tool icons (Phosphor, MIT) in `ui/assets/icons/`. The font is loaded when the app starts, so nothing needs
installing. If the file is missing, the app falls back to Windows' Segoe UI.

Small fades show what reacts to the mouse. They are switched off when Windows' Animation
effects setting is off.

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

# how v4 was made: the same two steps on the Places365 ResNet18
# (resnet18_places365.pth.tar from places2.csail.mit.edu, saved in data\datasets\places_cnn)
python -m models.train_scenesense data\ade_subset data\datasets\places365\prepared --places-net data\datasets\places_cnn\resnet18_places365.pth.tar --save --out data\scenesense_v4\step1.pt
python -m models.train_scenesense data\ade_subset data\datasets\places365\prepared data\datasets\indoor67\prepared --places-net data\datasets\places_cnn\resnet18_places365.pth.tar --base data\scenesense_v4\step1.pt --save --out data\scenesense_v4\scenesense_v4.pt

# the specific scene type, only shown (one layer on v4's numbers): score it, then --save --out FILE to keep it
python -m models.train_scene_detail data\datasets\places365 --other data\ade_subset data\datasets\indoor67\prepared

# score any versions on photos none of them trained on (leaked duplicates are left out)
python -m eval.scenesense_eval models\checkpoints\scenesense_v3.pt models\checkpoints\scenesense_v4.pt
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
