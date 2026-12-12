#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge GPT/Hermes labels with LocateAnything refinement results.

Outputs:
- hard_cases/review_needed/merged_annotations.jsonl
- hard_cases/review_needed/merge_report.json
- hard_cases/review_needed/manual_review_template.csv
"""
import csv
import json
import time
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
OUT_DIR = WORKFLOW_DIR / "hard_cases" / "review_needed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def estimate_expected_count(gpt):
    values = []
    for obj in gpt.get("objects", []):
        text = str(obj.get("count_estimate", "")).lower()
        digits = [int(x) for x in __import__("re").findall(r"\d+", text)]
        if "+" in text and digits:
            values.append(max(digits))
        elif len(digits) >= 2:
            values.append(round(sum(digits[:2]) / 2))
        elif digits:
            values.append(digits[0])
    return sum(values) if values else 0


def norm_cat(cat):
    cat = str(cat or "").strip().lower()
    cat = cat.replace(" cluster", "").replace(" tree", "").replace(" fruit", "")
    for needle, canonical in [
        ("blueberr", "blueberry"), ("apple", "apple"), ("pear", "pear"),
        ("orange", "orange"), ("tomato", "tomato"), ("grape", "grape"),
        ("strawberr", "strawberry"), ("peach", "peach"), ("banana", "banana"),
        ("eggplant", "eggplant"), ("onion", "onion"), ("pepper", "pepper"),
        ("zucchini", "zucchini"),
    ]:
        if needle in cat:
            return canonical
    return {"berries": "blueberry", "berry": "blueberry"}.get(cat, cat)


def normalize_locate(loc):
    if not loc:
        return None
    loc = json.loads(json.dumps(loc, ensure_ascii=False))
    counts = {}
    for det in loc.get("detections", []):
        det["category"] = norm_cat(det.get("category"))
        counts[det["category"]] = counts.get(det["category"], 0) + 1
    loc["category_counts"] = counts
    loc["num_detections"] = len(loc.get("detections", []))
    return loc


def grade_sample(gpt, loc):
    detections = int(loc.get("num_detections", 0)) if loc else 0
    expected = estimate_expected_count(gpt)
    action = gpt.get("recommended_action", "")
    needs_review = any(o.get("need_human_review") for o in gpt.get("objects", []))
    if action == "reject_or_use_as_negative" or not gpt.get("objects"):
        return "negative", "no target object from GPT label"
    if not loc:
        return "D", "missing LocateAnything result"
    if detections <= 0:
        return "D", "zero detection after refine"
    if needs_review:
        return "B", "usable after human review"
    if expected and detections and 0.5 <= detections / max(expected, 1) <= 1.8:
        return "A", "count roughly matches GPT estimate"
    return "C", "count mismatch or uncertain quality"


def main():
    rows = []
    report = []
    for gp in sorted(GPT_DIR.glob("*.gpt.json")):
        gpt = load_json(gp)
        image_id = gpt["image_id"]
        lp = LOC_DIR / f"{image_id}.locate.json"
        loc = normalize_locate(load_json(lp)) if lp.exists() else None
        grade, reason = grade_sample(gpt, loc)
        item = {
            "schema_version": "1.0",
            "image_id": image_id,
            "image": gpt.get("image", f"{image_id}.jpg"),
            "source_image": str((GPT_DIR / gpt.get("image", f"{image_id}.jpg")).resolve()),
            "caption": gpt.get("caption", ""),
            "gpt_objects": gpt.get("objects", []),
            "locate_status": loc.get("status") if loc else "missing",
            "profile": loc.get("profile") if loc else None,
            "queries": loc.get("queries", []) if loc else gpt.get("locateanything_queries", []),
            "detections": loc.get("detections", []) if loc else [],
            "num_detections": loc.get("num_detections", 0) if loc else 0,
            "category_counts": loc.get("category_counts", {}) if loc else {},
            "raw_box_counts": loc.get("raw_box_counts", {}) if loc else {},
            "none_box_counts": loc.get("none_box_counts", {}) if loc else {},
            "expected_count_estimate": estimate_expected_count(gpt),
            "quality_grade": grade,
            "grade_reason": reason,
            "needs_human_review": grade in {"B", "C", "D"},
        }
        rows.append(item)
        report.append({
            "image_id": image_id,
            "grade": grade,
            "reason": reason,
            "detections": item["num_detections"],
            "categories": item["category_counts"],
            "expected": item["expected_count_estimate"],
        })

    merged_path = OUT_DIR / "merged_annotations.jsonl"
    with merged_path.open("w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    review_path = OUT_DIR / "manual_review_template.csv"
    with review_path.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=[
            "image", "quality_grade", "needs_human_review", "expected_count_estimate",
            "detected_count", "category_counts", "accepted", "correct_categories",
            "missed_objects", "wrong_classes", "duplicate_boxes", "bad_boxes", "notes"
        ])
        wr.writeheader()
        for item in rows:
            wr.writerow({
                "image": item["image"],
                "quality_grade": item["quality_grade"],
                "needs_human_review": item["needs_human_review"],
                "expected_count_estimate": item["expected_count_estimate"],
                "detected_count": item["num_detections"],
                "category_counts": json.dumps(item["category_counts"], ensure_ascii=False),
                "accepted": "" if item["needs_human_review"] else "yes",
                "correct_categories": "",
                "missed_objects": "",
                "wrong_classes": "",
                "duplicate_boxes": "",
                "bad_boxes": "",
                "notes": item["grade_reason"],
            })

    summary = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(rows),
        "grade_counts": {g: sum(1 for r in rows if r["quality_grade"] == g) for g in ["A", "B", "C", "D", "negative"]},
        "results": report,
        "outputs": {"merged_annotations": str(merged_path), "manual_review_template": str(review_path)},
    }
    report_path = OUT_DIR / "merge_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
