#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export merged hard-case annotations into v1_seed JSONL and YOLO labels."""
import json
import shutil
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
MERGED = WORKFLOW_DIR / "hard_cases" / "review_needed" / "merged_annotations.jsonl"
DATASET = WORKFLOW_DIR / "datasets" / "v1_seed"
IMAGES = DATASET / "images"
LABELS = DATASET / "labels_yolo"
DATASET.mkdir(parents=True, exist_ok=True)
IMAGES.mkdir(parents=True, exist_ok=True)
LABELS.mkdir(parents=True, exist_ok=True)

LABELS_ORDER = [
    "apple", "orange", "pear", "grape", "blueberry", "strawberry", "peach", "tomato", "banana",
    "plum", "apricot", "cherry", "raspberry", "blackberry", "mango", "pineapple", "watermelon",
    "melon", "kiwi", "pomegranate", "fig", "avocado", "papaya", "dragon fruit", "persimmon",
    "lychee", "longan", "guava", "lemon",
    "eggplant", "onion", "pepper", "zucchini"
]
LABEL_MAP = {name: i for i, name in enumerate(LABELS_ORDER)}
EXPORT_GRADES = {"A", "B", "C", "negative"}


def read_merged():
    if not MERGED.exists():
        raise SystemExit(f"missing merged annotations: {MERGED}")
    for line in MERGED.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def yolo_line(det, width, height):
    cat = det.get("category")
    if cat not in LABEL_MAP:
        return None
    box = det["box"]
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    vals = [max(0.0, min(1.0, v)) for v in (xc, yc, bw, bh)]
    return f"{LABEL_MAP[cat]} " + " ".join(f"{v:.6f}" for v in vals)


def main():
    exported = []
    skipped = []
    for item in read_merged():
        grade = item.get("quality_grade")
        if grade not in EXPORT_GRADES:
            skipped.append({"image": item.get("image"), "reason": f"grade {grade} not exported"})
            continue
        src = Path(item["source_image"])
        if not src.exists():
            skipped.append({"image": item.get("image"), "reason": "source image missing"})
            continue
        dst = IMAGES / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

        width = None
        height = None
        detections = item.get("detections", [])
        if detections:
            loc_path = WORKFLOW_DIR / "hard_cases" / "locate_refined" / f"{item['image_id']}.locate.json"
            if loc_path.exists():
                loc = json.loads(loc_path.read_text(encoding="utf-8"))
                width = loc.get("image_size", {}).get("width")
                height = loc.get("image_size", {}).get("height")
        if not width or not height:
            from PIL import Image
            with Image.open(dst) as im:
                width, height = im.size

        yolo_lines = []
        if grade != "negative":
            for det in detections:
                line = yolo_line(det, width, height)
                if line:
                    yolo_lines.append(line)
        (LABELS / f"{src.stem}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        record = {
            "image": str(dst),
            "label_yolo": str(LABELS / f"{src.stem}.txt"),
            "image_id": item["image_id"],
            "caption": item.get("caption", ""),
            "quality_grade": grade,
            "needs_human_review": item.get("needs_human_review", True),
            "num_detections": len(yolo_lines),
            "category_counts": item.get("category_counts", {}),
            "source": "gpt_locateanything_hardcase_workflow",
        }
        exported.append(record)

    ann_path = DATASET / "annotations.jsonl"
    ann_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in exported), encoding="utf-8")
    (DATASET / "label_map.json").write_text(json.dumps(LABEL_MAP, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"exported": len(exported), "skipped": skipped, "dataset_dir": str(DATASET), "annotations": str(ann_path)}
    (DATASET / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
