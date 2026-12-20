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
| See how the blur check and its thresholds were chosen | [blur_metric_evaluation.md](blur_metric_evaluation.md) |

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
