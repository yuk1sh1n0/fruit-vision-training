#!/usr/bin/env python3
import json
from pathlib import Path
from PIL import Image

BASE = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
DS = BASE / "datasets/fruit_single_target_wide_final_test"
REPORTS = BASE / "reports"


def vec3(v):
    return isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)


def main():
    ann = DS / "annotations.jsonl"
    rows = [json.loads(x) for x in ann.read_text(encoding="utf-8").splitlines() if x.strip()] if ann.exists() else []
    issues = []
    fruit_total = 0
    visible_total = 0
    min_dist = None
    for r in rows:
        if r.get("camera", {}).get("mode") != "single_target_wide":
            issues.append({"frame_id": r.get("frame_id"), "issue": "wrong_camera_mode"})
        rgb = Path(r.get("rgb", ""))
        if not rgb.exists():
            issues.append({"frame_id": r.get("frame_id"), "issue": "missing_rgb"})
        elif Image.open(rgb).size != (768, 768):
            issues.append({"frame_id": r.get("frame_id"), "issue": "bad_rgb_size"})
        fruits = r.get("fruits", [])
        fruit_total += len(fruits)
        visible_total += sum(1 for f in fruits if f.get("visible"))
        if len(fruits) != 1:
            issues.append({"frame_id": r.get("frame_id"), "issue": "expected_one_fruit", "count": len(fruits)})
        if sum(1 for f in fruits if f.get("visible")) != 1:
            issues.append({"frame_id": r.get("frame_id"), "issue": "single_fruit_not_visible"})
        for f in fruits:
            for key in ("world_position_m", "model_center_world_m", "camera_position_m", "dimensions_m"):
                if not vec3(f.get(key)):
                    issues.append({"frame_id": r.get("frame_id"), "issue": "bad_vec3", "field": key})
            d = float(f.get("distance_to_camera_m", 0))
            min_dist = d if min_dist is None else min(min_dist, d)
            if d < 0.45:
                issues.append({"frame_id": r.get("frame_id"), "issue": "fruit_too_close"})
            if not f.get("model_path") or not Path(f["model_path"]).exists():
                issues.append({"frame_id": r.get("frame_id"), "issue": "missing_model_path"})
    report = {"samples": len(rows), "fruit_total": fruit_total, "visible_total": visible_total, "minimum_distance_m": min_dist, "issues": issues, "workflow": "single_true_3d_fruit_wide_camera_xyz", "execution_policy": "open_blender_gui_only"}
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "fruit_single_target_wide_verify_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if issues else 0)


if __name__ == "__main__":
    main()
