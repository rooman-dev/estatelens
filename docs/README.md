# EstateLens documentation

EstateLens is a Windows desktop app that batch-processes real-estate photos. It reads
camera RAW brackets, merges each bracket into one evenly lit image, straightens
vertical lines, replaces dull skies on exteriors, and exports web-ready JPEGs with
location data removed.

## Start here

| If you want to… | Read |
|---|---|
| Know where the project stands and what to do next | [STATUS.md](STATUS.md) |
| Understand what each of the nine modules does | [MODULES.md](MODULES.md) |
| Install, run the app or batch tool, run the tests | [SETUP_AND_RUN.md](SETUP_AND_RUN.md) |
| Shoot new brackets for testing | [SHOOTING_GUIDE.md](SHOOTING_GUIDE.md) |
| See how the modules are tested and the latest numbers | [TESTING.md](TESTING.md) |
| Read the results on one page, in plain words | [RESULTS.md](RESULTS.md) |
| See how the blur check and its thresholds were chosen | [blur_metric_evaluation.md](blur_metric_evaluation.md) |

## Credits and licences

- **Places365:** SceneSense uses the ResNet18 taught on Places365 by B. Zhou, A. Lapedriza, A. Khosla,
  A. Oliva and A. Torralba (*Places: A 10 million Image Database for Scene Recognition*, TPAMI 2017), shared under
  **CC BY** at [github.com/CSAILVision/places365](https://github.com/CSAILVision/places365). Changed by us: its
  answer layer is replaced by our two small layers, and it is stored at half precision. A third small layer
  (`scenesense_detail_v1.pt`, the specific scene type) was taught by us on Places365 photos.
- **Depth Anything V2 (Small):** Room Light uses this network by L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and
  H. Zhao (*Depth Anything V2*, NeurIPS 2024), with the DINOv2 encoder of Meta Platforms, Inc., from
  [github.com/DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2). Code and Small weights
  are under the **Apache License 2.0** ([licence text](../models/depth_anything/LICENSE)). Changed by us: only the code that
  runs the Small model is kept, and its weights are stored at half precision. The Base and Large models are for
  non-commercial use only and must not be used here.
- **Our training photos are for research use only** (ADE20K, Places365, MIT Indoor-67). That is fine for this
  final year project; a commercial product would need other training photos.

## Older records (kept for history)

| File | What it is |
|---|---|
| [test_report_2026-11-28.md](test_report_2026-11-28.md) | Full verification report on the first 16 brackets. Some parts are now out of date; [STATUS.md](STATUS.md) lists which |
| [interior_visual_review_2026-09-30.md](interior_visual_review_2026-09-30.md) | Hadeed's visual review of 15 batch outputs |
| [hadeed_progress.md](hadeed_progress.md) | Hadeed's progress record, 30 September |

## Keeping these up to date

Whoever changes the behaviour of a module also updates [MODULES.md](MODULES.md) and
[STATUS.md](STATUS.md) in the same commit. Numbers in these files must come from a
real run, and each one says what it was measured on.
