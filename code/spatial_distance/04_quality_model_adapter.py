#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from quality_features import predict_quality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="D:/date/contemporary file/fruit_quality_workflow/models/baseline_numpy_v2_label_truth.npz")
    args = ap.parse_args()
    print(json.dumps(predict_quality(Path(args.image), Path(args.model)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
