# Loss report — fruit quality classification (translated from Chinese)

Source (Chinese): `D:\date\contemporary file\fruit_quality_workflow\reports\Loss报告_水果质量判断.md`
Chart: `charts/quality_loss_curve_measured_and_illustrative.png` (measured solid
line + one grey **illustrative** dashed line for a hypothetical LoRA transfer).

## 0. A distinction you must keep straight

| what you might want | actual state |
|---------------------|--------------|
| ① current model (numpy logistic regression v2) loss | **yes, MEASURED** (1800 steps, 6 logged points) |
| ② hypothetical "LocateAnything LoRA transfer" loss | **NO — never trained**; the grey dashed line in the chart is illustrative, not measured |
| ③ existing LocateAnything model loss | see `logs/locateanything_loss_report.md` (vendor pre-training) |

In short: **this model's loss is real and "drops beautifully" — but beautiful is
useless here because the accuracy is fake (overfitting).**

## 1. Measured: numpy logistic regression v2 training loss
Data: `value/metrics/quality_baseline_report.json`
Model: `value/weights/baseline_numpy_v2_label_truth.npz`

### 1.1 Training config  [MEASURED]
- model: numpy hand-written logistic regression (binary).
- input 128x128; features = colour mean/std, HSV stats, bright/dark pixel ratio,
  edge/texture strength, centre-vs-global colour difference.
- EPOCHS 1800, LR 0.04, L2 0.001.
- label policy: manifest/source labels are ground truth; conflicts are model errors.
- 73 images (good 21 / bad 52) → train 51 / val 11 / test 11.

### 1.2 Loss trajectory  [MEASURED, all 6 logged points]

| step | loss    | drop vs prev | drop vs start |
|-----:|--------:|-------------:|--------------:|
|    1 | 0.693148| —            | 0.0%          |
|  100 | 0.377056| 45.6%        | 45.6%         |
|  300 | 0.255641| 32.2%        | 63.1%         |
|  600 | 0.182749| 28.5%        | 73.6%         |
| 1200 | 0.124306| 32.0%        | 82.1%         |
| 1800 | 0.098972| 20.4%        | **85.7%**     |

Shape: start 0.693148 ≈ ln 2 = 0.6931 (perfect binary "random" init — no bias
leak). Monotonic descent, no bumps; decreasing step sizes = normal log-like
convergence.

### 1.3 Accuracy produced alongside loss  [MEASURED]

| set | n | good/bad | accuracy |
|-----|--:|---------:|---------:|
| train | 51 | 15/36 | **1.0000** |
| val   | 11 |  3/8  | 0.7273 |
| test  | 11 |  3/8  | **0.6364** |
| full labelled | 73 | 21/52 | 0.9041 |

Grades A 58 / B 8 / C 7 / D 0; 7 hard cases (reproduced in both runs).

### 1.4 Key reading: this loss curve does NOT prove ability
`train 1.0000 − test 0.6364 = 36.4 percentage points` — classic **overfitting**:
loss fell to 0.099 while train accuracy hit 100% ⇒ the model memorised the 51
training images rather than learning "what a bad fruit is".

Further evidence: v1 → v2 (class weighting + light augmentation + richer
features) produced **identical numbers** — the changes had zero effect; the
bottleneck is data (73 images, good:bad = 1:2.5 imbalance), not modelling.

### 1.5 The 7 recurring hard cases (see `logs/quality_training_log.md` for the table)
Two clusters: (a) 4 "light-blemish bad predicted good" (small-area blemishes are
invisible to whole-image colour stats); (b) 2 "real-scene good predicted bad"
(orchard background swamps the fruit). This is the ceiling of colour/texture
statistics, and the reason a CNN / CLIP / VLM successor is warranted.

## 2. Hypothetical LocateAnything LoRA transfer loss  [EXPECTED / ILLUSTRATIVE]
The grey dashed line is **illustrative form, not measured**.

| item | numpy baseline (current) | LoRA transfer (expected) |
|------|--------------------------|--------------------------|
| loss form | cross-entropy | generative token loss (answer tokens only) |
| start magnitude | 0.6931 (= ln2, binary) | ~2–3 (vocab-scale, not comparable) |
| expected shape | 6-point smooth monotonic | fast drop → plateau → slow tail |
| expected end | 0.0990 | possibly <0.1 (73 small samples + pretrained prior fits easily) |
| danger signal | — | train loss very low while val/test frozen = catastrophic forgetting / memorisation |

Rule to follow: a LoRA version is "effective" **only if it beats the numpy
baseline test 0.6364**, and it must be judged by **macro-F1 + confusion matrix**
— with good:bad = 21:52, "always predict bad" already scores 71% accuracy, so
accuracy alone would be misleading.

## 3. Data source list
- `value/metrics/quality_baseline_report.json` — 6-point loss + train/val/test.
- `predict_and_grade_report.json` (source tree) — full agreement 0.9041, A/B/C/D.
- `split_dataset_report.json` (source tree) — split + per-set class distribution.
- `logs/raw/train_iter_{1,2}_20260801_*.log` — raw run logs.
- `hard_cases/review_needed/training_hard_cases_label_truth.{csv,jsonl}` (source tree) — 7 hard cases.
- `value/weights/baseline_numpy_v2_label_truth.npz` — real model weights.
