#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export human-reviewed YES rows from reports/review_index.csv into datasets/v1_reviewed.

Rules:
- accepted=yes -> export as A-grade human-reviewed sample.
- accepted=fix -> do NOT export as truth; save to needs_fix_review.csv/json for next iteration.
- accepted=no -> reject; save to rejected_review.csv/json.
- blank -> pending; save to pending_review.csv/json.
"""
import csv
import json
import random
import shutil
import time
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
REVIEW_INDEX = WORKFLOW_DIR / "reports" / "review_index.csv"
MERGED = WORKFLOW_DIR / "hard_cases" / "review_needed" / "merged_annotations.jsonl"
DATASET = WORKFLOW_DIR / "datasets" / "v1_reviewed"
IMAGES = DATASET / "images"
LABELS = DATASET / "labels_yolo"
REPORTS = DATASET / "review_decision_reports"
SEED = 20260721

LABELS_ORDER = [
    "apple", "orange", "pear", "grape", "blueberry", "strawberry", "peach", "tomato", "banana",
    "plum", "apricot", "cherry", "raspberry", "blackberry", "mango", "pineapple", "watermelon",
    "melon", "kiwi", "pomegranate", "fig", "avocado", "papaya", "dragon fruit", "persimmon",
    "lychee", "longan", "guava", "lemon",
    "eggplant", "onion", "pepper", "zucchini"
]
LABEL_MAP = {name: i for i, name in enumerate(LABELS_ORDER)}


def norm_image_id(s):
    s = str(s or "").strip()
    if s.isdigit():
        return f"{int(s):06d}"
    return s


def load_jsonl_by_image_id(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        out[str(item.get("image_id"))] = item
    return out


def read_review_rows():
    with REVIEW_INDEX.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["image_id_norm"] = norm_image_id(r.get("image_id"))
        r["accepted_norm"] = (r.get("accepted") or "").strip().lower()
    return rows


def yolo_line(det, width, height):
    cat = str(det.get("category") or "").strip().lower()
    if cat not in LABEL_MAP:
        return None
    box = det.get("box") or {}
    try:
        x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1 or width <= 0 or height <= 0:
        return None
    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    vals = [max(0.0, min(1.0, v)) for v in (xc, yc, bw, bh)]
    return f"{LABEL_MAP[cat]} " + " ".join(f"{v:.6f}" for v in vals)


def get_image_size(item, src):
    loc_path = WORKFLOW_DIR / "hard_cases" / "locate_refined" / f"{item['image_id']}.locate.json"
    if loc_path.exists():
        loc = json.loads(loc_path.read_text(encoding="utf-8"))
        w = (loc.get("image_size") or {}).get("width")
        h = (loc.get("image_size") or {}).get("height")
        if w and h:
            return int(w), int(h)
    from PIL import Image
    with Image.open(src) as im:
        return im.size


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fieldnames})


def split_and_write(records):
    records = list(records)
    rng = random.Random(SEED)
    records.sort(key=lambda r: r.get("image_id", ""))
    rng.shuffle(records)
    n = len(records)
    if n == 0:
        splits = {"train": [], "val": [], "test": []}
    elif n < 5:
        splits = {"train": records, "val": [], "test": []}
    else:
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        splits = {
            "test": records[:n_test],
            "val": records[n_test:n_test + n_val],
            "train": records[n_test + n_val:],
        }
    for name, rows in splits.items():
        (DATASET / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {k: len(v) for k, v in splits.items()}


def main():
    if not REVIEW_INDEX.exists():
        raise SystemExit(f"missing review index: {REVIEW_INDEX}")
    DATASET.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    # Clean previous exported dataset files only inside v1_reviewed.
    for d in (IMAGES, LABELS):
        for p in d.glob("*"):
            if p.is_file():
                p.unlink()
    for name in ["annotations.jsonl", "train.jsonl", "val.jsonl", "test.jsonl", "label_map.json", "reviewed_export_report.json", "split_report.json"]:
        p = DATASET / name
        if p.exists():
            p.unlink()

    rows = read_review_rows()
    merged = load_jsonl_by_image_id(MERGED)

    decisions = {"yes": [], "fix": [], "no": [], "pending": []}
    exported = []
    skipped_yes = []
    unknown_categories = {}

    for r in rows:
        acc = r["accepted_norm"]
        bucket = acc if acc in {"yes", "fix", "no"} else "pending"
        decisions[bucket].append(r)
        if acc != "yes":
            continue
        image_id = r["image_id_norm"]
        item = merged.get(image_id)
        if not item:
            skipped_yes.append({"image": r.get("image"), "image_id": image_id, "reason": "missing merged annotation"})
            continue
        src = Path(r.get("original_image_path") or item.get("source_image") or "")
        if not src.exists():
            skipped_yes.append({"image": r.get("image"), "image_id": image_id, "reason": f"source missing: {src}"})
            continue
        dst = IMAGES / src.name
        shutil.copy2(src, dst)
        width, height = get_image_size(item, src)
        yolo_lines = []
        for det in item.get("detections", []):
            line = yolo_line(det, width, height)
            if line:
                yolo_lines.append(line)
            else:
                cat = str(det.get("category") or "").strip().lower()
                unknown_categories[cat] = unknown_categories.get(cat, 0) + 1
        label_path = LABELS / f"{src.stem}.txt"
        label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        record = {
            "image": str(dst.resolve()),
            "label_yolo": str(label_path.resolve()),
            "image_id": image_id,
            "caption": item.get("caption", ""),
            "quality_grade": "A",
            "source": "human_reviewed_yes_from_review_index",
            "num_detections": len(yolo_lines),
            "category_counts": item.get("category_counts", {}),
            "review_notes": r.get("notes", ""),
            "original_grade": r.get("grade", ""),
            "original_detected_count": r.get("detected_count", ""),
        }
        exported.append(record)

    ann_path = DATASET / "annotations.jsonl"
    ann_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in exported), encoding="utf-8")
    (DATASET / "label_map.json").write_text(json.dumps(LABEL_MAP, ensure_ascii=False, indent=2), encoding="utf-8")
    splits = split_and_write(exported)

    fieldnames = ["image_id", "image", "grade", "detected_count", "category_counts", "original_image_path", "annotated_image_path", "suggested_action", "accepted", "notes"]
    write_csv(REPORTS / "accepted_yes_exported.csv", decisions["yes"], fieldnames)
    write_csv(REPORTS / "needs_fix_review.csv", decisions["fix"], fieldnames)
    write_csv(REPORTS / "rejected_review.csv", decisions["no"], fieldnames)
    write_csv(REPORTS / "pending_review.csv", decisions["pending"], fieldnames)
    for name, data in decisions.items():
        (REPORTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "review_index": str(REVIEW_INDEX),
        "dataset_dir": str(DATASET),
        "decision_counts": {k: len(v) for k, v in decisions.items()},
        "accepted_yes": len(decisions["yes"]),
        "exported": len(exported),
        "skipped_yes": skipped_yes,
        "splits": splits,
        "images": len(list(IMAGES.glob("*"))),
        "labels_yolo": len(list(LABELS.glob("*.txt"))),
        "total_yolo_boxes": sum(len(p.read_text(encoding="utf-8").splitlines()) for p in LABELS.glob("*.txt")),
        "unknown_categories": {k:v for k,v in unknown_categories.items() if k},
        "reports_dir": str(REPORTS),
    }
    (DATASET / "reviewed_export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATASET / "split_report.json").write_text(json.dumps({"seed": SEED, "total": len(exported), "splits": splits}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
