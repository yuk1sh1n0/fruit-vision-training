#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Estimate single-fruit 3D center position and distance from rendered RGB images.

The task target is the fruit center point. The script compares predicted camera-frame
XYZ/distance against Blender truth stored in each training JSON.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image

CLASS_SIZE_PRIOR_M = {
    "lemon": 0.085,
    "orange": 0.085,
    "strawberry": 0.075,
}


def is_target_pixel(r, g, b, category):
    mx = max(r, g, b)
    mn = min(r, g, b)
    sat = mx - mn
    if category == "lemon":
        return r > 115 and g > 100 and b < 115 and sat > 30
    if category == "orange":
        return r > 120 and g > 60 and b < 105 and (r - b) > 40 and sat > 30
    if category == "strawberry":
        return (r > 110 and g < 145 and b < 145 and sat > 30) or (g > 75 and r < 130 and b < 120)
    return sat > 40 and mx > 90


def estimate_image_center_and_diameter(image_path, category):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    xs = []
    ys = []
    for y in range(h):
        for x in range(w):
            r, g, b = img.getpixel((x, y))
            if is_target_pixel(r, g, b, category):
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span_x = max(1.0, float(x_max - x_min + 1))
    span_y = max(1.0, float(y_max - y_min + 1))
    if span_x * span_y < 100:
        return None
    return {
        "estimated_image_center_px": [(x_min + x_max + 1) / 2.0, (y_min + y_max + 1) / 2.0],
        "estimated_visible_diameter_px": span_x,
        "estimated_visible_height_px": span_y,
    }


def intrinsics(camera, width, height):
    fx = float(camera["focal_length_mm"]) / float(camera["sensor_width_mm"]) * width
    fy = float(camera["focal_length_mm"]) / float(camera["sensor_height_mm"]) * height
    return fx, fy, width / 2.0, height / 2.0


def estimate_camera_xyz(center_and_diameter, category, camera, image_size):
    width, height = image_size
    fx, fy, cx0, cy0 = intrinsics(camera, width, height)
    center_x, center_y = center_and_diameter["estimated_image_center_px"]
    visible_diameter_px = max(1.0, center_and_diameter["estimated_visible_diameter_px"])
    size_prior = CLASS_SIZE_PRIOR_M.get(category, 0.085)

    z_forward = fx * size_prior / visible_diameter_px
    x_right = (center_x - cx0) * z_forward / fx
    y_up = (cy0 - center_y) * z_forward / fy
    distance = math.sqrt(x_right * x_right + y_up * y_up + z_forward * z_forward)

    return {
        **center_and_diameter,
        "size_prior_m": size_prior,
        "estimated_camera_xyz_m": [x_right, y_up, z_forward],
        "estimated_distance_m": distance,
    }


def calc_errors(pred_xyz, truth_xyz, pred_dist, truth_dist):
    dx = pred_xyz[0] - truth_xyz[0]
    dy = pred_xyz[1] - truth_xyz[1]
    dz = pred_xyz[2] - truth_xyz[2]
    return {
        "x_error_m": dx,
        "y_error_m": dy,
        "z_depth_error_m": dz,
        "position_error_m": math.sqrt(dx * dx + dy * dy + dz * dz),
        "distance_error_m": pred_dist - truth_dist,
        "absolute_distance_error_m": abs(pred_dist - truth_dist),
    }


def iter_training_json(dataset_dir):
    for path in sorted(dataset_dir.glob("training_*.json")):
        yield path


def evaluate_dataset(dataset_dir):
    rows = []
    issues = []
    for meta_path in iter_training_json(dataset_dir):
        rec = json.loads(meta_path.read_text(encoding="utf-8"))
        fruits = rec.get("fruits", [])
        if len(fruits) != 1:
            issues.append({"file": meta_path.name, "issue": "fruit_count_not_1", "count": len(fruits)})
            continue
        fruit = fruits[0]
        category = fruit.get("category")
        image_path = dataset_dir / f"{meta_path.stem}.png"
        if not image_path.exists():
            issues.append({"file": meta_path.name, "issue": "missing_image", "image": str(image_path)})
            continue

        image = Image.open(image_path)
        center_and_diameter = estimate_image_center_and_diameter(image_path, category)
        if center_and_diameter is None:
            issues.append({"file": meta_path.name, "issue": "center_estimation_failed"})
            continue

        pred = estimate_camera_xyz(center_and_diameter, category, rec["camera"], image.size)
        truth_xyz = [float(x) for x in fruit["camera_position_m"]]
        truth_dist = float(fruit["distance_to_camera_m"])
        err = calc_errors(pred["estimated_camera_xyz_m"], truth_xyz, pred["estimated_distance_m"], truth_dist)

        round_no = None
        parts = meta_path.stem.split("_")
        if len(parts) > 1 and parts[0] == "training":
            try:
                round_no = int(parts[1])
            except ValueError:
                pass

        rows.append({
            "round": round_no,
            "frame_id": meta_path.stem,
            "category": category,
            "model_id": fruit.get("model_id"),
            "image": str(image_path.resolve()).replace("\\", "/"),
            "training_json": str(meta_path.resolve()).replace("\\", "/"),
            "truth_camera_xyz_m": truth_xyz,
            "truth_world_xyz_m": fruit.get("model_center_world_m"),
            "truth_distance_m": truth_dist,
            "truth_dimensions_m": fruit.get("dimensions_m"),
            **pred,
            **err,
            "pass_distance_abs_error_le_0_05m": err["absolute_distance_error_m"] <= 0.05,
            "pass_distance_abs_error_le_0_10m": err["absolute_distance_error_m"] <= 0.10,
            "pass_distance_abs_error_le_0_20m": err["absolute_distance_error_m"] <= 0.20,
            "pass_position_error_le_0_15m": err["position_error_m"] <= 0.15,
        })

    rows.sort(key=lambda r: (r["round"] if r["round"] is not None else 999, r["frame_id"]))
    n = len(rows)
    def avg(key):
        return sum(float(r[key]) for r in rows) / n if n else None
    def count(key):
        return sum(1 for r in rows if r[key])

    report = {
        "dataset_dir": str(dataset_dir.resolve()).replace("\\", "/"),
        "task": "fruit_center_3d_position_and_distance_estimation",
        "target_point": "fruit_center",
        "estimator": "image center point + visible diameter + pinhole camera + category size prior",
        "rounds_evaluated": n,
        "issues": issues,
        "mean_absolute_distance_error_m": avg("absolute_distance_error_m"),
        "mean_position_error_m": avg("position_error_m"),
        "mean_x_abs_error_m": sum(abs(float(r["x_error_m"])) for r in rows) / n if n else None,
        "mean_y_abs_error_m": sum(abs(float(r["y_error_m"])) for r in rows) / n if n else None,
        "mean_z_abs_error_m": sum(abs(float(r["z_depth_error_m"])) for r in rows) / n if n else None,
        "pass_distance_abs_error_le_0_05m": count("pass_distance_abs_error_le_0_05m"),
        "pass_distance_rate_abs_error_le_0_05m": count("pass_distance_abs_error_le_0_05m") / n if n else 0,
        "pass_distance_abs_error_le_0_10m": count("pass_distance_abs_error_le_0_10m"),
        "pass_distance_rate_abs_error_le_0_10m": count("pass_distance_abs_error_le_0_10m") / n if n else 0,
        "pass_distance_abs_error_le_0_20m": count("pass_distance_abs_error_le_0_20m"),
        "pass_distance_rate_abs_error_le_0_20m": count("pass_distance_abs_error_le_0_20m") / n if n else 0,
        "pass_position_error_le_0_15m": count("pass_position_error_le_0_15m"),
        "pass_position_rate_error_le_0_15m": count("pass_position_error_le_0_15m") / n if n else 0,
        "rows": rows,
    }
    return report


def write_report(dataset_dir, report):
    out_json = dataset_dir / "3d_distance_position_estimation_report.json"
    out_csv = dataset_dir / "3d_distance_position_estimation_report.csv"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "round", "frame_id", "category", "model_id",
        "truth_camera_xyz_m", "estimated_camera_xyz_m", "truth_world_xyz_m",
        "truth_distance_m", "estimated_distance_m", "absolute_distance_error_m", "position_error_m",
        "x_error_m", "y_error_m", "z_depth_error_m",
        "estimated_image_center_px", "estimated_visible_diameter_px", "size_prior_m",
        "pass_distance_abs_error_le_0_05m", "pass_distance_abs_error_le_0_10m",
        "pass_distance_abs_error_le_0_20m", "pass_position_error_le_0_15m",
        "truth_dimensions_m", "image", "training_json",
    ]
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for row in report["rows"]:
            wr.writerow({k: row.get(k) for k in fields})
    return out_json, out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dirs", nargs="+")
    args = ap.parse_args()
    summary = []
    for ds in args.dataset_dirs:
        dataset_dir = Path(ds)
        report = evaluate_dataset(dataset_dir)
        out_json, out_csv = write_report(dataset_dir, report)
        summary.append({
            "dataset_dir": report["dataset_dir"],
            "rounds_evaluated": report["rounds_evaluated"],
            "mean_absolute_distance_error_m": report["mean_absolute_distance_error_m"],
            "mean_position_error_m": report["mean_position_error_m"],
            "pass_distance_rate_abs_error_le_0_10m": report["pass_distance_rate_abs_error_le_0_10m"],
            "pass_position_rate_error_le_0_15m": report["pass_position_rate_error_le_0_15m"],
            "report_json": str(out_json.resolve()).replace("\\", "/"),
            "report_csv": str(out_csv.resolve()).replace("\\", "/"),
            "issues": report["issues"],
        })
    print(json.dumps({"datasets": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
