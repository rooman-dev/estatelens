# Setup and running

## Install (Windows)

```powershell
py -3.14 -m venv venv          # 3.13 also works; the team laptop uses 3.13.3
venv\Scripts\activate
pip install -r requirements.txt
```

Optional: install **ExifTool** and put it on PATH. Without it, web copies carry no
camera metadata and the GPS tests are skipped.

Create a `data\` folder yourself: it is gitignored, so it isn't in a fresh clone.

## Desktop app

```powershell
python main.py
```

1. Choose the folder with the RAW files. The list shows the brackets found and any warnings.
2. Tick the steps you want (half size, align, straighten, sky, web export, match tone).
3. Press **Process**. Each row shows what each step did, or why it skipped.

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

Takes about 4 minutes. Expected: all pass, 2 skipped (need ExifTool), 1 expected
failure (deliberate, see [TESTING.md](TESTING.md)). Tests that need local photos skip
themselves when the photos aren't there.

## Retraining SceneSense

Needs the ADE20K subset in `data\ade_subset` (downloaded locally, never committed):

```powershell
python -m models.train_scenesense data\ade_subset          # cross-validation only
python -m models.train_scenesense data\ade_subset --save   # also writes the weights
```

Runs on the CPU in about 4 minutes. AeroSwap training is described in
`models/checkpoints/README.md` (it needs a GPU, so Colab was used).

## What is never committed

- `data/` (photos, datasets, outputs, databases). Photos contain GPS and sometimes people.
- Image files anywhere except `ui/assets/` and `eval/figures/`.
- Model weights only on purpose: the three in `models/checkpoints/` are committed deliberately so the app works after cloning.
