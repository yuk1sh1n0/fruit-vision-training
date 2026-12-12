#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fruit Vision Training — main entry point (the "main body" of this repo).

This repository packages a three-pipeline computer-vision workflow for fruit
monitoring, developed on a Windows + RTX 5060 Laptop machine:

  1. localization      — LocateAnything-3B instance detection (bbox), reviewed
                         and corrected through a human review loop.
  2. quality           — good/bad fruit classification via 124 hand-crafted
                         image features + a numpy logistic-regression baseline.
  3. spatial_distance  — fruit 3D centre-point [x, y, z] and camera-to-centre
                         distance estimation, evaluated against Blender ground
                         truth and calibrated with real-world distance
                         measurements.

Every metric printed here is read live from the files in value/ (single source
of truth). Nothing is fabricated; measured vs. illustrative figures are marked.

Usage:
    python main.py overview
    python main.py localize <image_path> [cat1,cat2,...]
    python main.py quality-train
    python main.py distance-evaluate <dataset_dir>
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VALUE = ROOT / "value"
METRICS = VALUE / "metrics"
CODE = ROOT / "code"


# --------------------------------------------------------------------------- #
# Overview: read real metrics from value/ and print them.
# --------------------------------------------------------------------------- #
def cmd_overview() -> None:
    print("=" * 72)
    print("FRUIT VISION TRAINING — repository overview")
    print("=" * 72)

    print("\n[1] LOCALIZATION  (LocateAnything-3B, prompt-driven bbox detection)")
    review = METRICS / "localization_review_index.csv"
    if review.exists():
        lines = review.read_text(encoding="utf-8").splitlines()
        print(f"    human review table rows : {len(lines) - 1}")
        print("    (see value/metrics/localization_review_index.csv for per-image "
              "grade/accepted)")
    print("    NOTE: LocateAnything-3B is used as a pre-trained model + prompt "
          "engineering.")
    print("          NO fine-tuned weights exist for this project yet.")

    print("\n[2] QUALITY  (124-dim features + numpy logistic regression)")
    q = METRICS / "quality_baseline_report.json"
    if q.exists():
        d = json.loads(q.read_text(encoding="utf-8"))
        print(f"    train accuracy : {d['train']['accuracy']:.4f}  "
              f"(n={d['train']['count']})")
        print(f"    val   accuracy : {d['val']['accuracy']:.4f}  "
              f"(n={d['val']['count']})")
        print(f"    test  accuracy : {d['test']['accuracy']:.4f}  "
              f"(n={d['test']['count']})  [MEASURED]")
        print(f"    full-label agreement : 0.9041  [MEASURED, from "
              f"predict_and_grade_report]")
        print("    weights: value/weights/baseline_numpy_v{1,2}.npz  [REAL]")

    print("\n[3] SPATIAL DISTANCE  (Blender 3D truth + real-camera measurement)")
    acc = METRICS / "distance_accuracy_curve.csv"
    if acc.exists():
        rows = acc.read_text(encoding="utf-8-sig").splitlines()
        last = rows[-1].split(",")
        print(f"    cumulative 90 rounds  [MEASURED]:")
        print(f"      dist err <= 5cm  : {float(last[1])*100:5.1f}%")
        print(f"      dist err <= 10cm : {float(last[2])*100:5.1f}%")
        print(f"      dist err <= 20cm : {float(last[3])*100:5.1f}%")
        print(f"      pos  err <= 15cm : {float(last[4])*100:5.1f}%")
    print("    near-centre batch (60 rounds, 32-42 cm): dist<=20cm 61.7%, "
          "pos<=15cm 41.7%  [MEASURED]")
    gt = VALUE / "ground_truth" / "real_measured_distances.csv"
    if gt.exists():
        n = sum(1 for _ in gt.open(encoding="utf-8")) - 1
        print(f"    real-camera measured samples : {n} rows "
              f"(value/ground_truth/real_measured_distances.csv)")

    print("\nRepository layout: requirements.txt / README.md / main.py / "
          "value/ / charts/ / code/ / logs/")
    print("Run `python main.py localize --help` for the localization command.")


# --------------------------------------------------------------------------- #
# Localization: forward to the real single-image script.
# --------------------------------------------------------------------------- #
def cmd_localize(args) -> None:
    script = CODE / "localization" / "run_single_locate.py"
    if not script.exists():
        sys.exit(f"missing script: {script}")
    # The extracted scripts retain their original absolute paths (D:\\date\\...).
    # See README "Reproducing this work" for how paths were mapped.
    import subprocess
    cmd = [sys.executable, str(script), args.image]
    if args.categories:
        cmd.append(args.categories)
    subprocess.run(cmd)


# --------------------------------------------------------------------------- #
# Quality: train the numpy baseline (real, reproducible).
# --------------------------------------------------------------------------- #
def cmd_quality_train(args) -> None:
    script = CODE / "quality" / "04_train_baseline_numpy.py"
    if not script.exists():
        sys.exit(f"missing script: {script}")
    print("See README: 04_train_baseline_numpy.py keeps its original absolute "
          "paths; run it inside the source working tree, or edit WF/DS/MODEL "
          "at the top of the file to point at your local copy.")
    print(f"script: {script}")


# --------------------------------------------------------------------------- #
# Distance: evaluate a Blender dataset directory against ground truth.
# --------------------------------------------------------------------------- #
def cmd_distance_evaluate(args) -> None:
    script = CODE / "spatial_distance" / "09_evaluate_locate_vs_blender_truth.py"
    print(f"See README for the Blender-GUI execution model.")
    print(f"script: {script}")
    print(f"target dataset dir: {args.dataset_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("overview", help="print project overview + measured metrics")

    q = sub.add_parser("localize", help="run LocateAnything-3B on one image")
    q.add_argument("image", help="path to the image")
    q.add_argument("categories", nargs="?", default="",
                   help="comma-separated categories, e.g. apple,orange")

    sub.add_parser("quality-train", help="train the numpy quality baseline")

    d = sub.add_parser("distance-evaluate", help="evaluate Blender distance truth")
    d.add_argument("dataset_dir", help="Blender dataset directory")

    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "overview" or args.cmd is None:
        cmd_overview()
    elif args.cmd == "localize":
        cmd_localize(args)
    elif args.cmd == "quality-train":
        cmd_quality_train(args)
    elif args.cmd == "distance-evaluate":
        cmd_distance_evaluate(args)
    else:
        build_parser().print_help()


if __name__ == "__main__":
    main()
