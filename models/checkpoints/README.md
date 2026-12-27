# AeroSwap ADE20K v2 (current default)

`aeroswap_ade_v2.pt` is v1 fine-tuned on ADE20K scenes that show sky next to
buildings, the boundary v1 got wrong. It is the default model of
`processing/aeroswap.py`. Same network, inputs and outputs as v1 (below).

**Format.** A training checkpoint, not TorchScript: a dict with `model` (the
`AeroSwapNet` state_dict), `epoch`, `val`, `train_images` and `val_images`.
`processing.aeroswap.load_model()` loads it into `AeroSwapNet(pretrained=False)`
with `torch.load(..., weights_only=True)`. Skipping TorchScript avoids the JIT
deprecation noted for v1. A test checks that the `.pt` path gives byte-identical
output to the `.ts` path for the same weights.

**Data.** ADE20K scene parsing release `ADEChallengeData2016` (Zhou et al.,
*Scene Parsing through ADE20K Dataset*, CVPR 2017; research / non-commercial
terms). Class numbers were read from the release's `objectInfo150.txt` (sky,
building, house). An image was kept if sky covered 5-70% of it and building or
house at least 2%. Masks are white where the label is sky. Images were resized
to 512x512 (area), masks with nearest neighbour. Training: the first 4,000
qualifying images of the `training` split after a seeded shuffle (seed 0).
Validation: all 404 qualifying images of the `validation` split. No SkyFinder
data was used; v1's weights carry that training.

**Training.** 28 November 2026 on a Google Colab GPU runtime, with the
unchanged `models/train_aeroswap.py`, after replacing its model constructor so
training started from v1's weights instead of ImageNet:

```text
--epochs 15 --batch-size 8 --accumulate 1 --train-per-camera 0 --val-per-camera 0
--lr 3e-4 --patience 3 --workers 0 --device cuda
```

The trainer uses a tenth of `--lr` for the encoder (3e-5) and the full value
for the decoder. All 15 epochs ran (no early stop, about 85 s each); the score
was still rising slightly at the end. Epoch 15 was selected.

**Results on the 404 ADE20K validation images** (pooled, threshold 0.5):

| Model | mIoU | Sky IoU | Background IoU |
| --- | ---: | ---: | ---: |
| v1 | 0.7216 | 0.6274 | 0.8159 |
| v2 | 0.9509 | 0.9265 | 0.9752 |

v2 was selected on these same images, so its score is slightly optimistic.
There is no separate ADE20K test result. On 8 fused photos from the project's
bracket set (none is a house exterior), v1 marked a ceiling, a brick wall, wired
glass and roofs as sky; v2 marked none of them. Its masks covered the visible
sky, apart from a few glass blocks beside one window opening. Validation on labelled property exteriors is
still needed before claiming real-estate performance.

SHA-256: `f4dcd72f6f78eb8ac83f276d89ab601a95546272498568b3216c28cac8173f6a`

# AeroSwap SkyFinder v1

`aeroswap_skyfinder_v1.ts` is the selected TorchScript sky segmentation model.
It accepts RGB float32 tensors shaped `[N, 3, 512, 512]` in the range `[0, 1]`
and returns sky probabilities shaped `[N, 1, 512, 512]`. Use `> 0.5` for a
binary mask. ImageNet normalization is built into the model.

The model was trained on the committed SkyFinder camera split using the
MobileNetV3-Small encoder in `models/aeroswap.py`. Training used the pinned
`requirements-train.txt` environment on WSL Ubuntu with an RTX 3050 Laptop
GPU. The exact command was:

```shell
python -m models.train_aeroswap --epochs 10 --batch-size 2 --accumulate 2 \
    --train-per-camera 250 --val-per-camera 250 --patience 3 --out data/aeroswap
```

This sampled 2,250 training images from 9 cameras and 750 validation images
from 3 separate cameras. Early stopping ended training after epoch 4; epoch 1
was selected with validation pooled mIoU 0.79511177. The three test cameras
were not used for training or model selection. The full test report is kept
in `eval/skyfinder_reference/aeroswap_test.json`.

SHA-256: `5e2015d5d9e5b5a60be9ac966713f020cba609a8aa52cd913ac486bce93f1069`

TorchScript worked in the pinned PyTorch 2.14.0 environment, although PyTorch
warns that its JIT API is not supported on Python 3.14 and could break in a
future release. Verify loading and inference after changing the runtime.

For desktop sky-mask previews, `models.infer_sky` reads an encoded image from
stdin and returns a 512x512 probability PNG on stdout. The desktop-side helper
in `processing/sky_preview.py` invokes it in a separate process. By default it
uses the desktop Python environment. On a machine where PyTorch runs in WSL,
create an ignored `data/sky_runtime.json` containing a command argument list,
for example:

```json
["wsl", "--", "/home/your-user/venv/bin/python", "-m", "models.infer_sky"]
```

The current development PC has this local configuration. Paths to the photo
are never sent to WSL; the image and mask travel as PNG bytes through the
process pipe.

In the desktop app, process a bracket, select its row, and click **Preview sky
mask**. Blue shows pixels AeroSwap would call sky; the yellow line shows the
predicted boundary. SceneSense warns when the photo is not confirmed as an
exterior; **Choose sky** remains disabled for those photos. On a confirmed
exterior, **Choose sky** accepts a JPEG or PNG and shows the full replacement
preview. **Save sky version** asks for a new filename and writes a separate
image only after that preview is visible. **Show photo** returns to the normal
after view. Neither preview nor save overwrites the fused JPEG or the sky
source image.
SceneSense may decline some genuine exteriors; those require a later reviewed
override rather than silently bypassing the gate.

The save flow has been checked on a SkyFinder exterior with a generated test
sky. It is a functional check, not validation on real estate exteriors. In
that test the model wrongly replaces parts of a roof, so the preview must be
reviewed carefully. The current dataset of 15 real property brackets contains
interiors only; an exterior property example is still needed to evaluate the
feature for its intended use.

# Depth Anything V2 Small (Room Light)

`depth_anything_v2_small.pt` (49.6 MB, SHA-256 `36e5f0f9f0e769bd9892413daaf1204637cbd6c61f7f53ddc730cc2e0f04b33a`): a state_dict
of 16-bit numbers, loaded by `models/depth_net.py` with `weights_only=True`. Used only by Room Light.

- **From** `depth_anything_v2_vits.pth` (99.2 MB, SHA-256 `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`) at
  [huggingface.co/depth-anything/Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small),
  downloaded on 28 December 2026. Changed by us only by storing every number at half precision.
- **Credit and licence:** L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and H. Zhao, *Depth Anything V2*, NeurIPS 2024.
  **Apache License 2.0**, text in `models/depth_anything/LICENSE`. The Base and Large weights are non-commercial: don't use them.
- **Checked** on house 1 photo 4: with the same 32-bit weights our shortened code gives the original code's depth (largest
  difference 0.00004 on a range of 0.3 to 7.1); with the 16-bit weights the largest difference is 0.009.

# SceneSense detail v1 (the specific scene type, only shown)

`scenesense_detail_v1.pt` (36 kB, SHA-256 `9cc28f358c54ae004ea20f970523d5d153c921f517bd8451e76806072a008aea`): one layer on
the 512 numbers of the frozen ResNet18 inside `scenesense_v4.pt`, which is only read. It works with v4 only.

- **Taught on** 5,200 Places365 validation photos: 3,700 of the 13 types and 1,500 of other places ("something else",
  never shown). The local copy has 100 photos per Places365 category, so the types have 100 to 800 photos, not 1,500.
- **Credit and licence:** Places365, B. Zhou, A. Lapedriza, A. Khosla, A. Oliva and A. Torralba (TPAMI 2017). The photos
  are for research use only, so this file is too.
- **Teach it again:** `python -m models.train_scene_detail data/datasets/places365 --save --out FILE`. Scores: docs/TESTING.md.

# SceneSense v4 (current default)

`scenesense_v4.pt` (22.4 MB, SHA-256 `d7a91964b0be85c29c0a1830387bb034eb77259b99be515320be9557af2fd52d`): default since 25 December 2026. If it can't be
used, v3 answers instead.

- **Frozen part:** the official ResNet18 taught on Places365 (`resnet18_places365.pth.tar`, 45.5 MB, from
  places2.csail.mit.edu), stored at half precision without its 365-way answer layer. Its makers (B. Zhou, A. Lapedriza,
  A. Khosla, A. Oliva, A. Torralba, "Places: A 10 million Image Database for Scene Recognition", TPAMI 2017) share the
  network under **CC BY**: name them wherever it is used.
- **Two small layers:** made with v3's recipe (commands in `docs/SETUP_AND_RUN.md`) from the same three datasets, with
  2,839 ADE20K photos instead of v3's 2,236. Those datasets are for research / non-commercial use.
- **Scores against v3**, about 20 ms a photo on the processor: see `docs/TESTING.md`.

# SceneSense v3 (fallback)

`scenesense_v3.pt` (2.0 MB, SHA-256 `23c76b6cfb8fc62b4f16c50702700b51dbe53fc80135bc09613c0e16886683fe`):
the same frozen ImageNet MobileNetV3-Small as v1 and the same file format, with retrained layers.
Default of `models/scenesense_net.py` from 15 to 25 December 2026.

**Made in two steps** (commands in `docs/SETUP_AND_RUN.md`):

1. *v2* (not shipped): both layers trained on 2,236 ADE20K + 4,480 Places365 photos. Places365:
   the official validation set (`val_256.tar`, 100 photos per category), 64 categories mapped to
   ADE20K names by `models/prepare_places.py`; 70 per category for training, 30 held back.
2. *v3*: v2's inside/outside layer and normalisation copied **unchanged**; the room layer trained
   again (`--base`) on 7,122 photos of **house rooms only** from ADE20K, Places365 and MIT Indoor-67
   (13 house-room categories, `models/prepare_indoor67.py`; MIT's official test list held back).
   Offices, classrooms, lobbies and waiting rooms were left out of the room layer.

Indoor-67 was taken from the Hugging Face copy `u5753411/MIT-Indoor-Scenes` because MIT's own
image link is dead; its split files match MIT's byte for byte, and MIT's own `TestImages.txt`
was used. All three datasets are for research / non-commercial use.

**Scores** on photos no version trained on, with 109 copies of training photos left out
(found by the duplicate check in `eval/scenesense_eval.py`, confirmed by eye):

| | v1 | v3 |
|---|---|---|
| Inside/outside, Places365 (1,917) | 1716 right, 57 wrong | 1757 right, 34 wrong (p = 0.0002) |
| Inside/outside, ADE20K (275) / Indoor-67 (207) | 272 / 200 right | 273 / 200 right |
| Room type, 279 rooms over the three sets | 176 right, 10 wrong | 182 right, 6 wrong (p = 0.42) |
| Our 17 brackets | | same answer as v1 for every photo |

Full table and method: `docs/TESTING.md`.

# SceneSense v1 (kept for comparison)

`scenesense_v1.pt` (2.0 MB, SHA-256 `623db5e6282ff0a756595eef379b831d66d17f704aebe772d1daea53c8e4e75f`): frozen ImageNet MobileNetV3-Small
(half precision) with two trained layers, interior/exterior and room type. Made by
`python -m models.train_scenesense data/ade_subset --save` from 2,236 ADE20K training photos
(research / non-commercial use), each also darkened, brightened and cropped tall.

5-fold cross-validation: scene 98.7-99.5% right over the four versions. On 335 ADE20K validation
photos, scored once after all choices were made: 331 right, 4 unsure, 0 wrong; rooms 66 of 87 right,
2 wrong, 19 not answered. The validation photos had been used earlier to measure the old rules.
