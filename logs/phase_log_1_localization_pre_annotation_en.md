# Phase Log: Pre-Human-Annotation Training and Workflow Iteration Summary

Generated at: 2026-07-22 14:54:44
Output folder: D:\date\contemporary file\训练过程
Main track: fruit/object recognition progressed from automatic inference, failure-case collection, hard-case expansion, and semi-automatic box localization to the stage where human annotation and transfer training can begin.

## 1. Current Stage Conclusion

Before full human annotation, the completed work should not be described as finished model-weight training. The real achievement is a validated data-preparation and auto-annotation pipeline for transfer training.

Completed outcomes:

- Set up Eagle 2.5 / LocateAnything-3B related inference on Windows 10 with an RTX 5060 Laptop GPU.
- Verified through multiple automatic inference experiments that generic VLM prompting alone is not stable enough for per-object fruit recognition with low misses and low false positives.
- Progressed from the early 7.8, 7.14, and 7.14-2 experiments toward specific-category detection, box-level localization, and per-individual counting where possible.
- Built a LocateAnything-Pro workflow: failure-case collection, real-photo hard-case expansion, semantic labeling, LocateAnything refinement, merge and grading, human review index, and trainable dataset export.
- Produced one human-reviewed dataset version, `datasets/v1_reviewed`: 42 images, 42 YOLO label files, 592 boxes, train / val / test = 30 / 6 / 6, with zero validation errors.
- Reached the point where human-annotation-driven transfer training can begin: human-confirmed or human-corrected boxes can now serve as ground truth for LoRA, adapter tuning, or detector fine-tuning.

Important clarification: the previous “training” was mainly workflow training, prompt strategy training, auto-labeling pipeline iteration, and dataset preparation. There is no evidence that a model has already been fine-tuned on human box ground truth. The next transfer-training stage should start from human-reviewed labels.

## 2. Stage One: Early Automatic Fruit Recognition Experiment (7.8)

The initial directory `D:\date\contemporary file\7.8` contained the earliest automatic recognition results. It proved that LocateAnything / VLM-based inference could generate fruit categories and boxes for some images, but it also exposed key problems:

- Some images had zero detections, later confirmed for examples such as 000003.jpg and 000020.jpg.
- Some outputs used the generic category `fruit`, such as 000008.jpg and 000013.jpg, which did not satisfy the need for concrete fruit categories.
- Dense scenes suffered from duplicate boxes, missing boxes, and class confusion.
- Small objects such as grapes and strawberries raised a granularity issue between clustered objects and individual-item counting.

The value of this stage was defining the problem boundary: automatic generic recognition is useful as a starting point, but it cannot be treated as transfer-training ground truth.

## 3. Stage Two: Focused Queries and Post-Processing Improvements (7.14)

In `D:\date\contemporary file\7.14`, the first major inference-strategy improvement was made based on the earlier review files and 7.8 results. `run_log_7.14.txt` and `1-2update report.md` show:

- Images: 13.
- Total boxes: 148 in 7.8 -> 233 in 7.14.
- Average boxes per image: 11.4 -> 17.9.
- Images with generic `fruit`: 2 -> 0.
- Zero-detection images remained at 2, although the affected samples changed.

Key changes:

- Removed the generic category `fruit`; used concrete labels such as apple, peach, tomato, grape, orange, and blueberry.
- Used per-image focused queries instead of one long class list for every image.
- Added frequently confused or missed categories such as tomato, blueberry, and peach.
- Skipped `<box>None</box>`, filtered tiny noise boxes and abnormal aspect-ratio boxes, and applied IoU NMS.
- Resized large images for inference and mapped coordinates back to original image space.

Positive results:

- 000003.jpg improved from zero boxes to tomato=2.
- 000005.jpg improved from one strawberry to two strawberries.
- 000010.jpg changed from all apple to apple + peach, reducing red-fruit confusion.
- 000008.jpg changed from `fruit=17` to `grape=62`, making the category concrete.

New or remaining problems:

- 000007.jpg increased from 3 boxes to 60 boxes, indicating serious over-detection.
- 000008.jpg with 62 grape boxes likely had duplication or overly fine granularity.
- 000013.jpg changed from two generic boxes to zero boxes, showing remaining misses after removing generic labels.
- 000020.jpg remained zero detection.

Conclusion: 7.14 was a meaningful inference and post-processing improvement, but it still could not be used directly as final training truth.

## 4. Stage Three: Run-Log-Driven Optimization (7.14-2)

In `D:\date\contemporary file\7.14-2`, a second optimization pass used the 7.14 run log and probing scripts. `run_log_7.14-2.txt` explicitly records “no weight fine-tuning”.

Main strategies:

- Created a different query plan for each image based on the previous run log.
- Used fallback multi-query for zero-detection images.
- Used a strict_dense profile for over-detected dense images.
- Continued to avoid the generic `fruit` category.

Key results:

- 000007.jpg: 60 boxes -> 36 boxes, reducing over-detection.
- 000008.jpg: 62 grape boxes -> 9 grape boxes, greatly reducing duplication or overly fine granularity.
- 000028.jpg: 41 apple boxes -> 35 apple boxes.
- 000003.jpg, 000005.jpg, 000010.jpg, and 000016.jpg retained usable detections.
- 000013.jpg and 000020.jpg remained zero-detection hard cases.

Conclusion: per-image strategy and targeted post-processing can significantly improve some errors, but zero-detection, missed objects, and real dense scenes still require human review and a larger hard-case set.

## 5. Stage Four: Failure-Case Collection and Workflow Creation

The workflow root was then created at `D:\date\contemporary file\locateanything_pro_workflow`. Script `scripts/01_collect_fail_cases.py` collected failure samples from existing LocateAnything batch outputs.

`reports/collect_fail_cases_report.json` shows:

- Time: 2026-07-15 17:15:26.
- Source directory: `D:/date/contemporary file/7.14-2`.
- Original image directory: `D:/date/contemporary file/7.8`.
- Collected failure samples: 7.
- Skipped samples: 6.

Collection rules included:

- Zero-detection samples.
- Samples with many `<box>None</box>` outputs.
- Samples with unknown labels.
- Samples with invalid coordinates, abnormal area, or abnormal aspect ratio.

This stage turned ad hoc trial-and-error observations into reusable hard cases.

## 6. Stage Five: Real-Photo Hard-Case Expansion and Semantic Label Resync

To avoid overfitting the process to the original 13 images, the workflow expanded the hard-case set using real photos. `hard_cases/_vision_resized/real_photo_100/merge_reindex_manifest.csv` contains 128 reindexed rows, and `reports/resync_gpt_labels_from_vision_resized_report.json` records 129 synchronized GPT/semantic labels.

Completed work:

- Expanded fruit/object hard cases from real photos.
- Prepared resized versions for visual review and subsequent localization.
- Synchronized GPT/Hermes-style semantic labels into `hard_cases/gpt_labeled`.
- Generated LocateAnything queries per image, such as concrete category queries and visible-object queries.

Key outcome:

- Built a 129-sample semantic-label foundation.
- Expanded from a small initial test batch toward a dataset scale more suitable for transfer training preparation.
- Preserved real-photo provenance and did not use AI-generated images as training sources.

## 7. Stage Six: LocateAnything-3B Secondary Localization and Box-Level Auto-Annotation

`scripts/03_run_locate_refine.py` uses local model `D:\date\models\LocateAnything-3B` to run box-level localization for samples in `hard_cases/gpt_labeled`, writing outputs into `hard_cases/locate_refined`.

Technical settings:

- Native Windows paths.
- `TRANSFORMERS_OFFLINE=1` for local offline model loading.
- `LA_FLASH_ATTN=sdpa` to avoid flash-attn build issues on Windows / Blackwell GPU.
- Default MAX_SIDE=1280, resizing large images for inference and mapping boxes back to original coordinates.
- Different profiles for normal, dense_single, and negative samples.
- Dense labels such as blueberry, grape, apple, pear, orange, and tomato use thresholds better suited for dense object scenes.
- Output parsing handles `<ref>...</ref><box>...</box>`, skips None boxes, normalizes categories, filters bad boxes, and applies same-class NMS.

Outputs:

- Per-image `.locate.json`.
- Per-image `.locate.csv`.
- Per-image `_refined_annotated.jpg` visualization.
- Raw responses, raw box counts, and None box counts for auditability.

This stage marks the transition from image-level recognition to box-level auto-annotation.

## 8. Stage Seven: Merge, Quality Grading, and Human Review Entry Point

`scripts/04_merge_and_grade.py` merges GPT/semantic labels with LocateAnything box outputs and produces:

- `hard_cases/review_needed/merged_annotations.jsonl`
- `hard_cases/review_needed/merge_report.json`
- `hard_cases/review_needed/manual_review_template.csv`

`merge_report.json` shows:

- Time: 2026-07-21 23:24:17.
- Merged samples: 129.
- Manual review template and merged annotation file were produced.

Grading logic:

- negative: semantic label says no target object or should be a negative sample.
- D: missing LocateAnything result or zero detection after refinement.
- B: usable only after human review.
- A: detection count roughly matches the GPT estimate and is a priority candidate.
- C: count mismatch or uncertain quality.

This stage converted automatic outputs into structured human-review material instead of treating model output as truth.

## 9. Stage Eight: Human Review Index and First Trainable Dataset Export

The active human review table is:

`D:\date\contemporary file\locateanything_pro_workflow\reports\review_index.csv`

Current status read from the file:

- Total rows: 129.
- accepted=yes: 44.
- accepted=fix: 25.
- accepted=no: 21.
- pending / blank: 39.

At export time in `reports/review_workflow_status_20260721.md`, the status was:

- yes: 42.
- fix: 27.
- no: 21.
- pending: 39.

`scripts/13_export_reviewed_from_review_index.py` uses these rules:

- `accepted=yes`: export as A-grade human-reviewed training data.
- `accepted=fix`: do not export as truth; save to needs_fix_review.
- `accepted=no`: reject and save to rejected_review.
- blank: save to pending review.

`datasets/v1_reviewed/reviewed_export_report.json` shows:

- Exported images: 42.
- YOLO label files: 42.
- Total YOLO boxes: 592.
- Unknown categories: 0.
- Skipped yes rows: 0.
- Train / val / test: 30 / 6 / 6.

Verification results:

- `annotations.jsonl`, `train.jsonl`, `val.jsonl`, and `test.jsonl` counts match the export report.
- Image count equals label-file count.
- Every YOLO label row has 5 columns.
- Every normalized YOLO coordinate is within [0, 1].
- Validation errors: 0.

This is the direct artifact that enables transfer training: a first YOLO-format dataset filtered by human review.

## 10. Stage Nine: Fix-Row Rerun and Failed/Bounded Attempts

For rows marked `fix`, additional localization repair was attempted. The full process is recorded in `reports/fix_rerun_workflow_report_20260721.md`.

Starting point:

- yes: 42.
- fix: 27.
- no: 21.
- pending: 39.

Why this was needed:

- Fix notes mostly said LocateAnything boxes were incomplete.
- Common issues included missed oranges, missed fruit on trees or on the right side, missed fruit in hand, fruit in blurry regions, and incomplete boxes.
- These rows could not be promoted to training truth without repair and review.

Attempt 1: high-recall rerun.

- MAX_SIDE=1280.
- MAX_QUERIES_PER_IMAGE=3.
- MAX_NEW_TOKENS=1024.
- Result: the second image stalled for several minutes, making this path impractical, so it was stopped.

Attempt 2: bounded low-load rerun.

- MAX_SIDE=640.
- MAX_QUERIES_PER_IMAGE=1.
- MAX_NEW_TOKENS=128.
- Result: completed rerun for all 27 fix images.

Low-load result:

- improved: 10.
- unchanged: 15.
- worse: 2.

Follow-up handling:

- Worse samples were restored from backup to avoid regressions.
- Final negative deltas after restore: 0.
- The 27 fix rows were not automatically promoted into `v1_reviewed`; they still require human confirmation.

Representative improvements:

- real_0064: 13 -> 20.
- real_0111: 15 -> 21.
- real_0063: 16 -> 21.
- real_0071: 16 -> 21.
- real_0088: 16 -> 21.
- real_0067: 16 -> 20.
- real_0079: 16 -> 20.
- 000016: 16 -> 19.
- real_0124: 15 -> 18.
- real_0062: 15 -> 17.

Restored samples because rerun was worse:

- 000003.
- real_0083.

This stage proved that automatic repair can help, but also confirmed that repaired outputs cannot be accepted as ground truth without human review.

## 11. Key Environment and Model Milestones

Environment and model adaptation were major parts of the work:

- Eagle 2.5-8B was deployed at `D:\date\models\Eagle2.5-8B`, but on RTX 5060 with about 8.5GB VRAM it requires CPU offload and is slow.
- 4-bit / 8-bit quantization paths were not reliable for the multimodal stack due to dtype mismatch issues in visual layers.
- flash-attn is difficult to build on Windows, so SDPA / fake flash_attn compatibility was used.
- LocateAnything-3B at `D:\date\models\LocateAnything-3B` can run grounding inference on the RTX 5060 and became the main workflow model.
- Because the network is constrained, installation and loading rely on local caches, HuggingFace access, mirrors, and offline loading.

These findings explain why the current transfer-training preparation is built around LocateAnything grounding outputs and detector-style data export, rather than using Eagle 8B as the main batch-processing model.

## 12. Why the Project Can Now Enter Human Annotation and Transfer Training

The current stage is ready for human-annotation-driven transfer training because:

1. The original automatic recognition problems have been demonstrated and documented.
2. A working local VLM / grounding environment exists.
3. Failure samples can be collected into reusable hard cases.
4. The candidate set has expanded to 129 real-photo samples with semantic labels and localization outputs.
5. `review_index.csv` now provides a structured human review entry point.
6. A first human-reviewed YOLO dataset has been exported: 42 images, 592 boxes, zero validation errors.
7. fix / no / pending rows are isolated and do not pollute training truth.
8. Automatic repair has been tested, including both useful improvements and practical limits.

Overall summary:

“The pre-human-annotation stage has completed automatic pre-labeling, hard-case mining, workflow validation, and the first human-reviewed dataset export. The project is now ready to move into human-annotation-driven transfer training.”

## 13. Recommended Next Steps

1. Continue reviewing pending rows in `reports/review_index.csv`.
2. Manually correct boxes for `accepted=fix` samples, then mark confirmed rows as yes.
3. Rerun `scripts/13_export_reviewed_from_review_index.py` to expand `datasets/v1_reviewed`.
4. Start transfer training or fine-tuning only after the human-confirmed dataset reaches a more stable size.
5. Preserve the current auto-label outputs, review table, export report, and split report as dataset-version evidence.

## 14. Main Evidence Files

- `D:\date\contemporary file\7.14\1-2update report.md`
- `D:\date\contemporary file\7.14\run_log_7.14.txt`
- `D:\date\contemporary file\7.14-2\run_log_7.14-2.txt`
- `D:\date\contemporary file\locateanything_pro_workflow\reports\collect_fail_cases_report.json`
- `D:\date\contemporary file\locateanything_pro_workflow\reports\resync_gpt_labels_from_vision_resized_report.json`
- `D:\date\contemporary file\locateanything_pro_workflow\hard_cases\review_needed\merge_report.json`
- `D:\date\contemporary file\locateanything_pro_workflow\reports\review_index.csv`
- `D:\date\contemporary file\locateanything_pro_workflow\reports\review_workflow_status_20260721.md`
- `D:\date\contemporary file\locateanything_pro_workflow\reports\fix_rerun_workflow_report_20260721.md`
- `D:\date\contemporary file\locateanything_pro_workflow\datasets\v1_reviewed\reviewed_export_report.json`
- `D:\date\contemporary file\locateanything_pro_workflow\datasets\v1_reviewed\split_report.json`
- `D:\date\contemporary file\locateanything_pro_workflow\datasets\v1_reviewed\label_map.json`
