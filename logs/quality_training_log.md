# FruitQuality — quality task training log (translated from the Chinese source)

Source (Chinese): `D:\date\contemporary file\fruit_quality_workflow\reports\training_log_two_runs_20260801_234811.md`
Raw logs: `logs/raw/train_iter_{1,2}_20260801_*.log`, `logs/raw/quality_training_two_runs.json`

## Goal
Build a good/bad fruit classification dataset and an iterable training loop.

- `good` — intact, ripe, harvestable, edible.
- `bad`  — rotten, mouldy, clearly damaged, badly blemished, over-ripe, unripe,
  or otherwise non-intact.
- Final images must be real photographs (orchards / vines / farms / natural
  observation scenes). AI images, stock composites, white-background product
  shots, watermarked images and non-fruit pollution are excluded.

## Data collection & cleaning
- Current final dataset: **73 images, 73 manifest rows**.
- Label policy: user-confirmed + `source_manifest.csv` labels are ground truth;
  a model-vs-label conflict is a *model error* — labels are never auto-edited.
- iNaturalist candidate batches were visually audited; taxon-drift batches were
  quarantined (0 merged), keyword batches kept 5, verified-taxon batches kept 10.

Final raw quality-label distribution (normalised to good/bad for training):

| raw label            | count |
|----------------------|------:|
| imperfect            |    12 |
| rotten               |    19 |
| blemished            |     5 |
| unripe               |    16 |
| good_harvestable     |     5 |
| good_harvestable_real_scene | 16 |

Normalised: **good 21 / bad 52** → train 51 / val 11 / test 11.

## Training (label-truth policy, after user confirmation)
- 124-dim hand-crafted features (colour mean/std, HSV stats, bright/dark pixel
  ratios, edge/texture strength, centre-vs-global colour difference, 4x4
  spatial colour grid, 12-bin colour histograms).
- Model: numpy logistic regression (binary), input 128x128.
- EPOCHS 1800, LR 0.04, L2 0.001, class weighting, light augmentation
  (mirror + brightness 0.9/1.1).
- Model files: `value/weights/baseline_numpy_v1.npz`,
  `value/weights/baseline_numpy_v2_label_truth.npz`.

## Two identical runs (v1 → v2 produced identical numbers ⇒ v2 changes had zero effect)

| metric                        | run 1        | run 2        |
|-------------------------------|--------------|--------------|
| time                          | 23:48:19→23  | 23:48:19→25  |
| images / manifest             | 73 / 73      | 73 / 73      |
| train accuracy                | 1.0000       | 1.0000       |
| val accuracy                  | 0.7273       | 0.7273       |
| test accuracy                 | **0.6364**   | **0.6364**   |
| full-label agreement          | 0.9041       | 0.9041       |
| A / B / C / D grade           | 58 / 8 / 7 / 0 | 58 / 8 / 7 / 0 |
| training hard cases           | 7            | 7            |

## The 7 recurring hard cases (reproduced in both runs)

| file            | truth | pred | source label               |
|-----------------|-------|------|----------------------------|
| quality_0016.jpg| bad   | good | rotten                     |
| quality_0020.jpg| bad   | good | unripe                     |
| quality_0024.jpg| good  | bad  | good_harvestable           |
| quality_0027.jpg| bad   | good | unripe                     |
| quality_0037.jpg| bad   | good | imperfect                  |
| quality_0072.jpg| good  | bad  | good_harvestable_real_scene|
| quality_0073.jpg| good  | bad  | good_harvestable_real_scene|

Two failure patterns dominate: (a) light blemishes on otherwise-good fruit are
invisible to whole-image colour statistics → 4 "bad predicted good"; (b) real
orchard backgrounds overwhelm the fruit statistics → 2 "good predicted bad".
This is the ceiling of colour/texture-stat features and motivates a
CNN / CLIP / VLM successor.

## Conclusion
The quality task now forms a closed, repeatable loop: real-photo collection →
staging → contact-sheet review → pollution quarantine → merge → manifest
alignment → label normalisation → split → baseline training → hard-case
extraction. The current model is a small-data baseline: **test accuracy 0.6364
must not be read as usable production accuracy.** The priority is more strictly
audited real good-fruit images and better good/bad class + fruit-species balance.
