# 3D fruit centre-point distance — training log (translated from Chinese source)

Source (Chinese): `D:\date\contemporary file\blender_spatial_fruit_workflow\datasets\training_log_3d_center_distance_latest.md`
Ground truth data: `value/ground_truth/blender_distance_truth_*.csv`
Curves: `charts/overall_3d_distance_accuracy_curve.png`, `charts/near_center_distance_accuracy_curve.png`

## Current state
As of this log, 90 rounds of 3D centre-point distance training/audit have been
completed. Core task:

1. Generate single-fruit real 3D scenes in the Blender GUI.
2. One fruit model per image.
3. Train/evaluate target = the fruit's **geometric centre point**.
4. Estimate the centre point in camera coordinates `[x, y, z]` and the
   camera-to-centre distance from the image.
5. Roll back against Blender ground truth `camera_position_m` and
   `distance_to_camera_m`.
6. Accuracy curves are updated per training round.

## Data directories (within the source working tree)
- `lemon_single_target_gui_rounds_001_010`
- `orange_single_target_gui_rounds_001_010`
- `final_mixed_lemon_orange_gui_005_005`
- `near_center_32_42cm_lemon10_orange10_gui`  ← current active dataset

## Batch records (measured)

| batch                     | rounds | ok | fail | dist<=5cm | dist<=10cm | dist<=20cm | pos<=15cm |
|---------------------------|-------:|---:|-----:|----------:|-----------:|-----------:|----------:|
| lemon_10_rounds           |     10 | 10 |    0 |     10.0% |      20.0% |      50.0% |      0.0% |
| orange_10_rounds          |     10 | 10 |    0 |     10.0% |      50.0% |      90.0% |      0.0% |
| mixed_5_lemon_5_orange    |     10 | 10 |    0 |      0.0% |      20.0% |      50.0% |      0.0% |
| near_center (32-42 cm)    |     60 | 55 |    5 |     21.7% |      35.0% |      61.7% |     41.7% |

## Overall accuracy (90 cumulative rounds)

- total rounds 90, successful 85, failed 5.
- dist err <= 5cm : 16.7%
- dist err <= 10cm: 33.3%
- dist err <= 20cm: 62.2%
- pos err <= 15cm : 27.8%

The near-centre batch lifted 3D position pass rate (`<=15cm`) from 0% (early
batches) to 41.7% — shrinking the space and targeting the fruit centre point is
the right direction, but not yet stable/useful.

## Key problems
1. **Centre estimation still fails** — 5/60 near-centre rounds failed centre
   extraction; colour/pose/shadow/edge-visibility changes destabilise it.
2. **Distance precision is unstable** — `<=20cm` reached 61.7% but `<=10cm` only
   35.0%, `<=5cm` only 21.7%. Single-image scale ambiguity + a fixed per-class
   size prior (0.085 m) are the main causes.
3. **Lemon vs orange differ** — orange was more stable in some batches; per-class
   error stats are needed instead of one overall number.

## What already works
- Centre-point (not surface / visible region) as the distance target — key fix.
- Near-distance framing (32-42 cm) enlarges the fruit and stabilises estimates.
- Curves update continuously; see `value/metrics/distance_accuracy_curve.csv`.

## Next steps
1. Keep appending to the near-centre dataset (20 rounds per batch: 10 lemon + 10 orange).
2. File numbering continues (next batch `training_061` … `training_080`).
3. Reduce centre-estimation failure rate from 5/60.
4. Report per-class accuracy (avoid orange masking lemon).
5. Calibrate the class size prior with the per-round real fruit size.
6. Primary targets to watch: dist <= 10cm and pos <= 15cm.

## Verdict
Near-centre centre-point ranging is currently the most effective direction. It
is usable as a pipeline validation and error-analysis set, but not yet at
stable practical accuracy; next phase must solve centre-estimation failures and
per-class size calibration.
