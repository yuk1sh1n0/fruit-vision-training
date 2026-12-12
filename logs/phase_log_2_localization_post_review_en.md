# Post-Human-Review Fruit Localization Iteration and Transfer-Training Preparation Log (English)

Generated under: `D:\date\contemporary file\训练过程`

This log documents the work performed after human annotation/review: fruit image recognition, localization, review feedback, inference workflow iteration, and preparation of data for future transfer learning. A key clarification is necessary: this stage did not yet perform weight fine-tuning of the model. The actual completed work is a closed loop consisting of model deployment, automatic localization inference, human review, review-driven inference optimization, direct result overwrite, statistics synchronization, and preparation of reviewed data for future transfer training.

A more accurate name for the current stage is:

- fruit localization pre-training data loop;
- human-review-driven fruit localization data iteration;
- LocateAnything inference workflow optimization;
- transfer-training data preparation stage.

Future transfer learning/fine-tuning should be performed after exporting the reviewed high-quality localization results.

---

## 1. Main Directories and Files

### 1.1 Main workflow directory

`D:\date\contemporary file\locateanything_pro_workflow`

This is the main fruit localization workflow directory. It contains:

- `hard_cases/gpt_labeled/`: original hard-case images and GPT/vision-label JSON files;
- `hard_cases/locate_refined/`: LocateAnything localization outputs, including JSON, CSV, and annotated images;
- `hard_cases/locate_refined/first all 726/`: full backup of previous results, verified to contain 128 JSON files, 128 CSV files, and 128 annotated images;
- `reports/review_index.csv`: the main human review table;
- `reports/direct_cover_review_feedback_20260726_134302/`: final report of the direct-overwrite review-feedback rerun;
- `scripts/`: script evidence for the entire workflow.

### 1.2 Main human review table

`D:\date\contemporary file\locateanything_pro_workflow\reports\review_index.csv`

This is the current primary human-review document. It has been updated in place; duplicate copies are not used as the source of truth.

Current statistics:

- total rows/images: 128;
- accepted=yes: 99;
- accepted=no: 24;
- accepted=fix: 5;
- total detected boxes: 3316;
- grade distribution: B=108, D=19, A=1.

Current accumulated category counts:

- apple: 1295;
- orange: 1131;
- pear: 383;
- plum: 376;
- blueberry: 82;
- peach: 40;
- eggplant: 3;
- red bell pepper: 3;
- onion: 1;
- tomato: 1;
- zucchini: 1.

The human-review columns are `accepted` and `notes`. During statistics synchronization, only fields such as `detected_count`, `category_counts`, `image`, `original_image_path`, and `annotated_image_path` are updated. Human decisions and notes are preserved.

---

## 2. Script Evidence Across the Workflow

The broader `D:\date\contemporary file` folder contains a large number of Python scripts. These scripts show the full trace of work from early batch localization, debugging, optimization, human review, review-driven reruns, candidate generation, and final direct overwrite.

### 2.1 Early fruit localization scripts

Early scripts are preserved in older experiment folders:

- `D:\date\contemporary file\7.8\batch_locate_fruits.py`
- `D:\date\contemporary file\7.8\continue_batch.py`
- `D:\date\contemporary file\7.8\fix_000028_annotate.py`
- `D:\date\contemporary file\7.14\step1_probe.py`
- `D:\date\contemporary file\7.14\improved_fruit_relocate_20260714.py`
- `D:\date\contemporary file\7.14\resume_focused_fruit_relocate_20260714.py`
- `D:\date\contemporary file\7.14-2\optimize_from_runlog_probe_20260714.py`

These scripts represent the first fruit localization attempts: batch inference, resuming interrupted jobs, single-image repair, probing from run logs, and improving prompts and localization logic. The early stage exposed several recurring issues:

1. generic queries caused missed detections;
2. long multi-class queries caused category interference;
3. dense fruit scenes had many small-object misses;
4. per-image repair needed JSON and annotated-image evidence;
5. interrupted jobs needed resume support.

### 2.2 LocateAnything-Pro formal workflow scripts

Formal workflow scripts are located under:

`D:\date\contemporary file\locateanything_pro_workflow\scripts`

Important scripts include:

- `01_collect_fail_cases.py`: collect hard/failure cases;
- `02_gpt_label_stub.py`: GPT-labeling stub;
- `03_run_locate_refine.py`: core LocateAnything localization inference script;
- `03_run_locate_refine_stub.py`: localization inference stub;
- `04_merge_and_grade.py`: merge outputs and assign grades;
- `05_export_dataset.py`: export dataset;
- `06_split_train_val_test.py`: train/validation/test split;
- `07_download_real_photos.py`: early real-photo download;
- `08_bootstrap_gpt_labels_from_sources.py`: bootstrap GPT labels from source metadata;
- `09_download_real_photos_bing.py`: Bing image download;
- `10_clean_real_photo_manifest.py`: clean real-photo manifest;
- `11_download_real_photos_bing_strict_topup.py`: strict real-photo top-up;
- `12_resync_gpt_labels_from_vision_resized.py`: resync GPT labels from resized vision material;
- `13_export_reviewed_from_review_index.py`: export reviewed data from review_index;
- `14_rerun_fix_rows_high_recall.py`: high-recall rerun for fix rows;
- `15_rerun_fix_rows_lowload.py`: low-load rerun for fix rows;
- `16_rerun_selected_review_notes.py` and `16_rerun_one_review_note.py`: rerun selected rows or a single image based on review notes;
- `17_rerun_all_non_yes_from_review.py`: attempt to rerun all non-yes images;
- `18_safe_rerun_non_yes_candidates.py`: safe candidate rerun workflow;
- `19_apply_review_feedback_candidates.py`: generate review-feedback candidates without overwriting;
- `20_apply_review_feedback_direct_cover.py`: final direct-overwrite script based on human feedback.

Together, these scripts form a complete audit trail: failure-case collection, initial labeling, localization, merging, grading, review, review-driven rerun, candidate comparison, and final overwrite.

---

## 3. Model and Runtime Environment

### 3.1 Model

The main localization model is:

`D:\date\models\LocateAnything-3B`

It is used for image grounding/localization and outputs object categories and bounding boxes.

### 3.2 Python environment

The primary environment is:

`D:\date\eagle_env`

The environment includes:

- PyTorch 2.8.0 with CUDA 12.8;
- LocateAnything-3B running on the RTX 5060 Laptop GPU;
- SDPA as a practical replacement for flash attention;
- Windows-native paths for workflow scripts.

### 3.3 Performance characteristics

The GPU has around 8.5GB of VRAM. LocateAnything-3B can run on it, but dense images, long queries, and multi-query fusion can be slow.

Typical runtimes observed:

- low-load negative/no-result images: around 4–30 seconds;
- ordinary dense images: around 50–150 seconds;
- extreme dense or multi-query images: 300–700 seconds;
- `000013`: 700.6 seconds;
- `real_0127`: 419.1 seconds.

---

## 4. Data Sources and Data Construction

### 4.1 Original data and hard cases

The current workflow is centered on `hard_cases`. The images are real fruit/orchard/farm/harvest-context photos, not AI-generated images.

Key folders:

- `hard_cases/gpt_labeled/`: original images and GPT initial labels;
- `hard_cases/_vision_resized/real_photo_100/`: reconstructed real-photo material and resized vision inputs;
- `hard_cases/locate_refined/`: final localization outputs.

### 4.2 Current output counts

The main `locate_refined` directory is complete:

- `.locate.json`: 128 files;
- `.locate.csv`: 128 files;
- `_refined_annotated.jpg`: 128 files.

This means each reviewed image has structured localization output and a visual annotated version.

---

## 5. Initial Automatic Localization Stage

The initial automatic localization workflow was:

1. collect hard images;
2. generate initial GPT/vision labels and recommended queries;
3. use LocateAnything to produce bounding boxes;
4. write JSON, CSV, and annotated images;
5. merge, grade, and generate a review index.

Core scripts:

- `01_collect_fail_cases.py`
- `08_bootstrap_gpt_labels_from_sources.py`
- `12_resync_gpt_labels_from_vision_resized.py`
- `03_run_locate_refine.py`
- `04_merge_and_grade.py`
- `13_export_reviewed_from_review_index.py`

The output of this stage was an auditable auto-labeling system in which each image has an original image, localization JSON, CSV, annotated image, and a row in the review table.

---

## 6. Human Review Stage

The human review table is:

`reports/review_index.csv`

Human-review fields:

- `accepted`: yes / no / fix;
- `notes`: detailed problem description, such as no result, boxes too large, missed many objects, wrong class, etc.

The human feedback revealed the major failure modes:

1. no result: some images had zero detections;
2. missed many objects: dense fruit scenes had serious under-detection;
3. boxes are too large: some boxes were too loose for training;
4. wrong class: class confusion, e.g. `real_0027` was originally orange but should be pear;
5. right/left side missing: objects on one side of the tree/image were missed;
6. dark/shadow areas: fruits in shadow were missed;
7. dense small fruits: apples, oranges, pears, and plums required higher recall.

---

## 7. Review-Driven Inference Iteration

### 7.1 Main principles

This stage did not simply rerun everything blindly. Instead, each image's human-review notes were parsed and converted into more targeted localization queries and processing profiles.

Main strategies:

- avoid generic `fruit` queries;
- extract concrete categories from notes, e.g. apple, orange, pear, plum;
- for `missed many objects`, add queries such as `all visible ... including small and partially occluded ones`;
- for `right side` or `left side`, add directional queries;
- for `boxes too large`, use `individual ..., tight bounding boxes, one box per object`;
- for `wrong class`, put the corrected class first;
- use a dense_single profile for dense scenes;
- use a negative/low-load profile for no-result images;
- preserve raw responses, raw box counts, and none counts for auditability.

### 7.2 Problems encountered and solutions

#### Problem 1: Direct overwrite caused regression

An early direct rerun caused `000003` to regress from 9 boxes to only 2–3 boxes. The user inspected the bad candidate and confirmed that it was worse.

Solution:

- delete the bad candidate outputs;
- skip `000003` in the final direct-overwrite script;
- preserve the older 9-box result;
- keep `000003` as accepted=fix in the review table.

#### Problem 2: Candidate result differed from main result

For `real_0027`, a candidate run corrected the class to pear, but the main directory still contained the old orange result.

Solution:

- copy/overwrite the pear candidate into the main `locate_refined` directory;
- current `real_0027` is 1 pear box;
- `real_0027` is now accepted=yes in the review index.

#### Problem 3: Backup and overwrite policy changed

Initially, the workflow used candidate directories and per-image backups. This was safe but inefficient. The user clarified that a full backup already existed:

`hard_cases/locate_refined/first all 726`

It contains 128 JSON files, 128 CSV files, and 128 annotated images. Therefore, the final policy changed to direct overwrite without extra per-image backups.

Final policy:

- verify the full backup exists and is complete;
- run `20_apply_review_feedback_direct_cover.py`;
- skip known regression case `000003`;
- directly overwrite the remaining 72 non-yes images.

#### Problem 4: Some high-recall runs were slow

Some dense images took a long time:

- `000013`: 700.6 seconds;
- `real_0127`: 419.1 seconds;
- `real_0088`: 510.7 seconds;
- `real_0085`: 302.5 seconds.

Mitigation:

- use different profiles for different image types;
- lower the load for no-result/negative images;
- keep high recall for dense images but limit query count;
- use `MAX_SIDE`, `MAX_QUERIES_PER_IMAGE`, and `MAX_NEW_TOKENS` to control compute cost.

---

## 8. Final Direct-Overwrite Iteration Results

Final script:

`D:\date\contemporary file\locateanything_pro_workflow\scripts\20_apply_review_feedback_direct_cover.py`

Final report directory:

`D:\date\contemporary file\locateanything_pro_workflow\reports\direct_cover_review_feedback_20260726_134302`

Final manifest:

```json
{
  "done": true,
  "report_dir": "D:\\date\\contemporary file\\locateanything_pro_workflow\\reports\\direct_cover_review_feedback_20260726_134302",
  "selected": 72,
  "covered": 72,
  "failed": 0,
  "skipped": [
    {
      "image_id": "000003",
      "reason": "skip_known_bad_regression"
    }
  ]
}
```

Final outcome:

- non-yes images processed: 72;
- directly overwritten: 72;
- failures: 0;
- skipped: `000003`;
- main directory remains complete with 128 JSON, 128 CSV, and 128 annotated images.

### 8.1 Representative improvements

- `000013`: 16 apple boxes → 136 apple boxes;
- `real_0027`: 1 orange box → 1 pear box, correcting the class;
- `real_0052`: 21 apple boxes → 80 apple boxes;
- `real_0084`: 1 orange box → 24 orange boxes;
- `real_0085`: 16 orange boxes → 42 orange boxes;
- `real_0088`: 21 pear boxes → 117 pear boxes;
- `real_0095`: 2 pear boxes → 105 pear boxes;
- `real_0113`: 16 plum boxes → 44 plum boxes;
- `real_0126`: 8 plum boxes → 23 plum boxes;
- `real_0127`: 3 plum boxes → 128 plum boxes.

### 8.2 Remaining issues

Current unresolved rows:

- accepted=no: 24;
- accepted=fix: 5.

Examples:

- `000003`: old 9-box result preserved, but right-side tomato/cherry tomato remains missed;
- `real_0080`: 82 orange boxes, but still has right-side missing issue;
- `real_0083`: 1 orange box, boxes too large;
- `real_0084`: 24 orange boxes, still missing objects on the left side;
- `real_0085`: 42 orange boxes, still missing objects on the right side;
- multiple no-result images remain zero, including real_0001, real_0002, real_0004, real_0006, etc.

These cases should be treated as hard cases or manually boxed examples rather than repeatedly rerun with higher recall.

---

## 9. Review Index Synchronization

After the direct-overwrite run, `review_index.csv` was synchronized in place. The updated fields were:

- `detected_count`;
- `category_counts`;
- `image`;
- `original_image_path`;
- `annotated_image_path`.

Preserved human fields:

- `accepted`;
- `notes`.

Synchronization results:

- statistic rows updated: 32;
- total rows: 128;
- missing JSON files: 0;
- accepted/notes preserved;
- accepted=yes: 99;
- accepted=no: 24;
- accepted=fix: 5;
- total detected boxes: 3316.

---

## 10. Readiness for Transfer Training

The current stage provides a strong foundation for transfer-training data preparation, but the data should be used in tiers.

### 10.1 Recommended training data

Use:

- the 99 accepted=yes rows;
- their corresponding JSON, CSV, and annotated images;
- boxes/classes that were accepted by human review.

These are the best candidates for high-quality localization training data.

### 10.2 Data not recommended for direct high-quality training

Do not directly use the following as high-quality training data:

- 24 accepted=no rows;
- 5 accepted=fix rows.

They are better used as:

- hard cases;
- negative/failure cases;
- future manual box annotation targets;
- evaluation set;
- next iteration material.

### 10.3 Recommended next transfer-training steps

1. Filter `review_index.csv` for accepted=yes;
2. export corresponding images and boxes;
3. compute class distribution and long-tail issues;
4. split into train/val/test;
5. keep no/fix rows as hard validation;
6. train a localization model or adapter;
7. evaluate against the hard cases;
8. do not mix unaccepted no/fix rows into the high-quality training set.

---

## 11. Transition to Fruit Quality Classification

A new sibling workflow has been created:

`D:\date\contemporary file\fruit_quality_workflow`

This workflow is for the next stage: fruit quality classification, i.e. deciding whether fruit is good or bad.

Existing document:

`D:\date\contemporary file\fruit_quality_workflow\docs\fruit_quality_training_workflow.md`

The task shifts from “where is the fruit?” to “what is the quality condition of the fruit?” Labels include:

- good / fresh;
- unripe;
- overripe;
- bruised;
- rotten / moldy;
- blemished / diseased.

Bing-based image collection was attempted, but generic image search proved unreliable. It downloaded off-topic images such as AI/visual-technology illustrations, news images, anime-related images, and unrelated animal images. These wrong images were deleted. The workflow then moved toward more reliable HuggingFace public fruit-quality datasets.

Fruit-quality script evidence:

- `fruit_quality_workflow/scripts/01_download_fruit_quality_images.py`: first Bing downloader, rejected due to off-topic results;
- `fruit_quality_workflow/scripts/02_download_fruit_quality_images_strict.py`: stricter Bing small-batch downloader, still unreliable;
- `fruit_quality_workflow/scripts/03_collect_from_hf_fruit_quality_datasets.py`: HuggingFace public dataset collector;
- `fruit_quality_workflow/scripts/restore_cute_animals_to_desktop.py`: temporary recovery script for accidentally downloaded cute-animal images, not part of the research workflow.

This records a methodological shift: from unreliable web image search to more controlled labeled public datasets.

---

## 12. Method Summary

Methods used in this stage:

1. VLM/grounding-based localization using LocateAnything-3B;
2. GPT/vision-assisted initial labeling;
3. review-index-driven human feedback loop;
4. query engineering based on human notes;
5. profile-based inference control: normal / dense_single / tight_box / negative;
6. image resizing to control inference load;
7. post-processing with small-box filtering, aspect-ratio filtering, and same-class NMS;
8. structured outputs: JSON, CSV, annotated images;
9. candidate generation and comparison before final direct overwrite;
10. direct overwrite after full backup verification;
11. statistics synchronization back into review_index while preserving human edits;
12. data tiering: yes rows for training, no/fix rows for hard cases.

---

## 13. Current Achievements

1. A complete fruit localization workflow was established;
2. the full script trail was preserved;
3. 128 real/hard images have complete localization outputs;
4. each image has JSON, CSV, and annotated image outputs;
5. a human review table was completed;
6. 72 review-feedback rows were directly rerun and overwritten;
7. final direct-overwrite failures: 0;
8. `000003` was preserved as a known regression/hard case;
9. review_index was synchronized to the latest statistics;
10. accepted=yes reached 99 rows;
11. the data is ready for transfer-training preparation;
12. a new fruit-quality workflow has been created for the next stage.

### 13.1 Accuracy, Acceptance Rate, and Improvement Ratio

In this log, “accuracy” is reported using the human-review acceptance criterion, i.e. the percentage of rows marked `accepted=yes`. Since the current stage does not have per-box IoU ground truth, strict object-detection metrics such as mAP/IoU are not claimed. Instead, the stage uses human acceptance rate and before/after detection-count improvement as practical quality indicators.

Human-review acceptance results:

- total reviewed images: 128;
- accepted=yes: 99;
- accepted=no: 24;
- accepted=fix: 5;
- human acceptance rate / stage-level practical accuracy: 99 / 128 = 77.34%;
- not accepted or still needing fixes: 29 / 128 = 22.66%.

Direct-overwrite iteration results:

- review-feedback rows directly processed: 72;
- successfully overwritten: 72;
- failed: 0;
- known regression skipped: `000003`;
- script execution success rate: 72 / 72 = 100%.

Detection-count improvement:

- total old boxes across the 72 rerun images: 927;
- total new boxes across the 72 rerun images: 2631;
- net increase: 1704 boxes;
- relative total box-count increase: 1704 / 927 = 183.82%;
- images with increased box count: 42 / 72 = 58.33%;
- images with non-decreased box count: 65 / 72 = 90.28%;
- images with decreased box count: 7 / 72 = 9.72%.

Important caveat: higher box count is not identical to strict accuracy improvement. For dense fruit scenes it usually indicates improved recall, but for cases such as oversized boxes or false positives, human review is still required. Final training data should continue to use `accepted=yes` as the quality gate.

---

## 14. Recommended Next Steps

### Localization training

1. Export the 99 accepted=yes rows as the initial training set;
2. keep no/fix rows as hard validation;
3. manually box remaining hard cases such as `000003`, `real_0080`, `real_0083`, `real_0084`, and `real_0085`;
4. train a localization model or adapter;
5. evaluate whether missed detections and oversized boxes are reduced;
6. keep `review_index.csv` as the primary human feedback table.

### Fruit quality classification

1. finish HuggingFace dataset download;
2. collect 200 fresh/rotten/defect images;
3. generate `source_manifest.csv`;
4. label images into good/rotten/moldy/bruised/etc.;
5. create `review_index_quality.csv`;
6. later combine localization crops with quality classification labels.

---

## 15. Conclusion

This stage produced a reproducible, auditable, human-feedback-driven fruit localization data iteration workflow. It was not a one-time inference run, and it was not yet model fine-tuning. Instead, it connected real images, automatic localization, human review, script-based reruns, direct overwrite, statistics synchronization, and transfer-training preparation into a complete workflow.

The core results are:

- `review_index.csv` is the primary human-review table;
- `locate_refined` is the current main localization-output directory;
- `direct_cover_review_feedback_20260726_134302` records the final overwrite process;
- 99 accepted=yes images are available for transfer-training preparation;
- remaining no/fix images serve as hard cases for future iterations.
