#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministically split v1_seed annotations into train/val/test."""
import json
import random
from pathlib import Path

DATASET = Path(r"D:\date\contemporary file\locateanything_pro_workflow\datasets\v1_seed")
ANN = DATASET / "annotations.jsonl"
SEED = 20260716


def read_records():
    if not ANN.exists():
        raise SystemExit(f"missing annotations: {ANN}")
    return [json.loads(line) for line in ANN.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    records = read_records()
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
        if not splits["train"]:
            splits["train"] = splits["val"]
            splits["val"] = []

    for name, rows in splits.items():
        (DATASET / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    report = {
        "seed": SEED,
        "total": n,
        "splits": {name: len(rows) for name, rows in splits.items()},
        "files": {name: str(DATASET / f"{name}.jsonl") for name in splits},
    }
    (DATASET / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
