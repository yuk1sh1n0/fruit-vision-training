# Loss report — LocateAnything-3B localization model (translated from Chinese)

Source (Chinese): `D:\date\contemporary file\blender_spatial_fruit_workflow\reports\Loss报告_LocateAnything定位.md`
Chart: `charts/locateanything_loss_curve_measured.png`

## 0. One-line conclusion
This project contains **two completely different kinds of "loss"** — keep them
apart:

| kind | exists? | data |
|------|---------|------|
| ① vendor's own pre-training loss (shipped with the model package) | yes, full 5000-step record | **MEASURED** |
| ② this project's own LocateAnything fine-tune loss | **NO — never trained, no weights** | — |
| ③ substitute monitor: inference error curves (90 rounds) | yes | **MEASURED** |

In short: the model was trained by the vendor; we only *use* it. Our own
"fine-tune loss" is currently empty.

## 1. Vendor pre-training loss  [MEASURED]
Data: `D:\date\models\LocateAnything-3B\trainer_state.json` + `all_results.json`
(shipped with the model release package).

### 1.1 Training config (read from trainer_state)
- global_step 5000 (completed); max_steps 5000; logging_steps 1 (5000 records).
- eval_steps 500 but **no eval records** in log_history (no val metrics shipped).
- save_steps 100; train_batch_size 1.
- num_train_epochs = 9223372036854775807 (int64 max = "no epoch cap, stop by steps").
- epoch (final) 0.069; total_flos 5.648e20; best_model_checkpoint absent.

### 1.2 Loss trajectory
- step 1 loss **0.8167** → step 5000 loss **0.2968**.
- minimum **0.2622** @ step 3141; range ~0.26–0.86.
- shape: fast drop over first ~100 steps, then a 0.28–0.40 plateau with no
  sustained downward trend.

`all_results.json`: epoch 0.069, train_loss 0.02278 (a *different* statistic —
  a moving average, not the per-step raw value; do not mix the two),
  train_runtime 3535.7 s (~58.9 min), 1.414 steps/s, 362.0 samples/s,
  samples "streaming".

### 1.3 Gradients & LR  [MEASURED]
- grad_norm first 17.97 → last 0.46 (drops <4 within ~100 steps).
- learning_rate 2e-8 → peak 1e-5 @ step 500 → 0 (linear warmup 500 + decay).

Reading: grad_norm 18→0.46 + a loss plateau = normal convergence; the 1e-5 peak
LR means this was a gentle *continued* pre-training, not from scratch.

### 1.4 Two cautions
1. This is **not this project's training** — it is the vendor's shipped log
   (likely a leftover training artifact).
2. **No validation metric exists** — log_history only has loss/grad_norm/lr.
   This loss shows the language-modelling objective converged; it says nothing
   about how well boxes are placed.

## 2. This project's LocateAnything fine-tune loss  [DOES NOT EXIST]
- LoRA / adapter / full fine-tune performed: **no**.
- Weight artifacts (best/last/adapter/.npz): **none**.
- Train/val loss curves: **none**.
- The `frozen_locateanything_pro_current_20260726_165333` snapshot (903 files /
  104.91 MB) is workflow + data assets, **no weights**.

LocateAnything's role here is "pre-trained model + prompt engineering" — its
ability is factory-level, never trained on fruit/orchard scenes.

## 3. Substitute monitor: inference error curves  [MEASURED]
This is what actually reflects localization ability.

### 3.1 Main localization pipeline (real photos)
- re-localised samples: 128 images / 385 files (`hard_cases/locate_refined/`).
- human review table: 128 rows (yes 99 / no 24 / fix 5).
- review-driven rerun: 72 covered → 42 improved / 23 same / 7 worse.
- main box count change: **927 → 2631**.
- single-image speed: model load 25.4 s, inference 24.4 s, VRAM 7.77 GB.

### 3.2 Blender spatial line (synthetic truth, 90 rounds)

| metric | cumulative 90 | near-centre 60 |
|--------|--------------:|---------------:|
| dist err <=10cm | 33.3% | 35.0% |
| dist err <=20cm | 62.2% | 61.7% |
| pos err <=15cm | 27.8% | **41.7%** |
| failed rounds | 5 | 5 (all center_estimation_failed) |

## 4. What a LoRA fine-tune loss would look like  [EXPECTED, NOT MEASURED]
Localization loss ≠ classification loss. Expect a flatter, slower descent than
classification, with a "coordinate-token loss stays higher than category-token
loss" layering. These are useful sanity checks for later — **no measured data
exists yet**.

## 5. Data source list
- `D:\date\models\LocateAnything-3B\trainer_state.json` — 5000-step loss/grad/lr.
- `D:\date\models\LocateAnything-3B\all_results.json` — training summary.
- `...\locateanything_pro_workflow\reports\review_index.csv` — human review.
- `...\locateanything_pro_workflow\reports\direct_cover_review_feedback_20260726_134302\` — rerun diff.
- `...\blender_spatial_fruit_workflow\datasets\overall_3d_training_accuracy_*.{png,csv,json}` — 90-round error curves.
- `...\single_runs\20260920_161237_...\result.json` — single-image timing/VRAM.
