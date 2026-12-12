<h1 align="center">Fruit Vision Experiments</h1>

<p align="center">
  <strong>Fruit detection, harvest-quality classification, and 3D ranging.</strong>
</p>

<p align="center">
  <a href="#fruit-localization">Localization</a> ·
  <a href="#fruit-quality">Quality</a> ·
  <a href="#3d-distance">3D Distance</a> ·
  <a href="#repository">Repository</a>
</p>

<p align="center">
  <a href="charts/quality_hard_cases_contact_sheet.jpg">
    <img src="charts/quality_hard_cases_contact_sheet.jpg" width="900" alt="Fruit quality review sheet showing orchard photos and good/bad prediction errors">
  </a>
  <br>
  <sub>Hard cases from the quality experiments. Open the image to read the labels and predictions.</sub>
</p>

| Localization | Quality | 3D distance |
| :--- | :--- | :--- |
| **128 images** reviewed by hand | **73 images** labeled good or bad | **90 trials** with Blender ground truth |
| LocateAnything-3B and prompt refinement | NumPy logistic regression on 124 image features | Camera-to-center distance and 3D center position |

## Fruit localization

A pretrained LocateAnything-3B model predicts fruit bounding boxes from a list of categories. Human review then guides prompt changes and targeted reruns on difficult images.

| Review outcome | Result |
| :--- | :--- |
| Initial review | 99 accepted · 24 rejected · 5 marked for fixes |
| 72 images rerun | **42 improved** · 23 unchanged · 7 worsened |

The localization experiments use the pretrained checkpoint with revised prompts. Fine-tuning is planned for a larger set of reviewed labels.

[Review table](value/metrics/localization_review_index.csv) · [Rerun notes](logs/phase_log_2_localization_post_review_en.md) · [Single-image script](code/localization/run_single_locate.py)

## Fruit quality

A CPU baseline uses 124 hand-crafted image features and NumPy logistic regression to predict the dataset’s good/bad labels.

| Split | Images | Accuracy |
| :--- | ---: | ---: |
| Train | 51 | 100% |
| Validation | 11 | 72.7% |
| Test | 11 | **63.6% (7/11)** |

Training loss fell from 0.693 to 0.099, while the test score stayed below the majority-class baseline of 8/11. The review sheet at the top shows where the classifier struggled, including unripe fruit in leafy scenes.

[Training curve](charts/quality_numpy_baseline_loss_curve.png) · [Metrics](value/metrics/quality_baseline_report.json) · [Baseline weights](value/weights/baseline_numpy_v2_label_truth.npz)

## 3D distance

The ranging experiments estimate a fruit’s center `[x, y, z]` in camera coordinates and its distance from the camera. Single-fruit lemon and orange scenes in Blender provide ground truth for both measurements. A separate USB-camera and VL53 sensor setup provides real-world calibration samples.

<p align="center">
  <a href="charts/overall_3d_distance_accuracy_curve.png">
    <img src="charts/overall_3d_distance_accuracy_curve.png" width="800" alt="Cumulative distance and 3D position error threshold pass rates across 90 Blender trials">
  </a>
</p>

| Error threshold | All 90 trials | 32–42 cm subset (60 trials) |
| :--- | ---: | ---: |
| Distance ≤ 5 cm | 16.7% | 21.7% |
| Distance ≤ 10 cm | 33.3% | 35.0% |
| Distance ≤ 20 cm | 62.2% | 61.7% |
| 3D position ≤ 15 cm | 27.8% | **41.7%** |
| Center estimation failures | 5 | 5 |

[Blender ground truth](value/ground_truth/blender_distance_truth_all_rounds.csv) · [Camera measurements](value/ground_truth/real_measured_distances.csv) · [Experiment notes](logs/distance_training_log.md)

## Repository

| Path | What’s inside |
| :--- | :--- |
| [`code/`](code/) | Localization and review scripts, NumPy training, Blender experiments, and camera capture |
| [`charts/`](charts/) | Accuracy curves, training curves, and image review sheets |
| [`value/`](value/) | Metrics, ground-truth records, calibration data, and NumPy weights |
| [`logs/`](logs/) | Experiment notes and raw run outputs |

<details>
<summary>Local setup and script entry points</summary>

Run the overview from the repository root with Python 3.11:

```bash
python main.py overview
```

| Task | Entry point | Setup used for the experiments |
| :--- | :--- | :--- |
| Localization | [`run_single_locate.py`](code/localization/run_single_locate.py) | LocateAnything-3B files and CUDA-enabled PyTorch on Windows |
| Quality training | [`04_train_baseline_numpy.py`](code/quality/04_train_baseline_numpy.py) | NumPy, Pillow, and the original labeled images and split manifests |
| 3D position estimation | [`10_estimate_3d_position_from_render.py`](code/spatial_distance/10_estimate_3d_position_from_render.py) | Rendered datasets from the Blender GUI workflow |
| Camera capture | [`live_view.py`](code/spatial_distance/camera/live_view.py) | USB camera, FFmpeg, and Tkinter |

The experiment scripts retain paths from the original Windows workspace. Update those paths for your local data and model files. See [requirements.txt](requirements.txt) for dependency notes.

</details>
