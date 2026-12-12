#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import json
from pathlib import Path

BASE = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
DEFAULT_DS = BASE / "datasets/apple_single_target_wide_rounds_001_010"


def box_to_xyxy(box):
    if isinstance(box, dict):
        return [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])]
    return [float(x) for x in box]


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def center_distance(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
    bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5


def load_truth_rows(dataset_dir):
    ann = dataset_dir / "annotations.jsonl"
    rows = []
    if ann.exists():
        for line in ann.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        for meta in sorted((dataset_dir / "metadata").glob("*.json")):
            rows.append(json.loads(meta.read_text(encoding="utf-8")))
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DS))
    ap.add_argument("--iou-threshold", type=float, default=0.50)
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    out_dir = dataset_dir / "round_locate_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_rows = load_truth_rows(dataset_dir)
    eval_rows = []

    for rec in truth_rows:
        frame_id = rec["frame_id"]
        fruit = rec.get("fruits", [{}])[0]
        truth_box = box_to_xyxy(fruit.get("bbox_xyxy_px", [0, 0, 0, 0]))
        locate_path = dataset_dir / "locate_results" / f"{frame_id}.locate.json"
        locate = json.loads(locate_path.read_text(encoding="utf-8")) if locate_path.exists() else {"detections": []}
        best = None
        for det in locate.get("detections", []):
            ai_box = box_to_xyxy(det["box"])
            score = iou_xyxy(truth_box, ai_box)
            row = {
                "rank": det.get("rank"),
                "category": det.get("category"),
                "ai_bbox_xyxy_px": ai_box,
                "iou": score,
                "center_error_px": center_distance(truth_box, ai_box),
            }
            if best is None or score > best["iou"]:
                best = row
        if best is None:
            best = {"rank": None, "category": None, "ai_bbox_xyxy_px": None, "iou": 0.0, "center_error_px": None}
        hit = best["iou"] >= args.iou_threshold
        round_no = None
        if frame_id.startswith("training_"):
            try:
                round_no = int(frame_id.split("_")[1])
            except Exception:
                round_no = None
        eval_rows.append({
            "round": round_no,
            "frame_id": frame_id,
            "image": rec["rgb"],
            "truth_model_id": fruit.get("model_id"),
            "truth_category": fruit.get("category"),
            "truth_world_xyz_m": fruit.get("model_center_world_m"),
            "truth_bbox_xyxy_px": truth_box,
            "ai_num_detections": locate.get("num_detections", 0),
            "best_ai_rank": best["rank"],
            "best_ai_category": best["category"],
            "best_ai_bbox_xyxy_px": best["ai_bbox_xyxy_px"],
            "best_iou": round(float(best["iou"]), 4),
            "center_error_px": None if best["center_error_px"] is None else round(float(best["center_error_px"]), 2),
            "hit_at_iou_0_50": hit,
            "locate_json": str(locate_path).replace("\\", "/"),
        })

    total = len(eval_rows)
    hits = sum(1 for r in eval_rows if r["hit_at_iou_0_50"])
    accuracy = hits / total if total else 0.0
    report = {
        "dataset_dir": str(dataset_dir).replace("\\", "/"),
        "rounds": total,
        "hits_iou_ge_0_50": hits,
        "accuracy_iou_ge_0_50": round(accuracy, 4),
        "iou_threshold": args.iou_threshold,
        "rows": eval_rows,
    }
    (out_dir / "round_locate_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "round_locate_evaluation.csv", "w", newline="", encoding="utf-8-sig") as f:
        fields = ["round", "frame_id", "truth_model_id", "truth_category", "truth_world_xyz_m", "truth_bbox_xyxy_px", "ai_num_detections", "best_ai_rank", "best_ai_category", "best_ai_bbox_xyxy_px", "best_iou", "center_error_px", "hit_at_iou_0_50", "image", "locate_json"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for row in eval_rows:
            wr.writerow(row)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
