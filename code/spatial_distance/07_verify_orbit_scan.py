#!/usr/bin/env python3
import json
from pathlib import Path
from PIL import Image

BASE = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
DS = BASE / "datasets/orbit_scan_test2"
REPORTS = BASE / "reports"


def vec3(v):
    return isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)


def main():
    ann = DS / "annotations.jsonl"
    rows = [json.loads(x) for x in ann.read_text(encoding="utf-8").splitlines() if x.strip()] if ann.exists() else []
    issues = []
    min_dist = None
    fruit_total = 0
    visible_total = 0
    model_ids = set()
    camera_positions = []
    for r in rows:
        cam = r.get("camera", {})
        camera_positions.append(tuple(cam.get("world_position_m", [])))
        if cam.get("mode") != "orbit_scan":
            issues.append({"frame_id": r.get("frame_id"), "issue": "camera_not_orbit_scan"})
        rgb = Path(r.get("rgb", ""))
        if not rgb.exists():
            issues.append({"frame_id": r.get("frame_id"), "issue": "missing_rgb", "path": str(rgb)})
        elif Image.open(rgb).size != (768, 768):
            issues.append({"frame_id": r.get("frame_id"), "issue": "bad_rgb_size", "size": Image.open(rgb).size})
        for f in r.get("fruits", []):
            fruit_total += 1
            model_ids.add(f.get("model_id"))
            visible_total += 1 if f.get("visible") else 0
            for key in ("world_position_m", "model_center_world_m", "camera_position_m", "dimensions_m"):
                if not vec3(f.get(key)):
                    issues.append({"frame_id": r.get("frame_id"), "fruit_id": f.get("fruit_id"), "issue": "bad_vec3", "field": key})
            d = float(f.get("distance_to_camera_m", 0))
            min_dist = d if min_dist is None else min(min_dist, d)
            if d < 0.45:
                issues.append({"frame_id": r.get("frame_id"), "fruit_id": f.get("fruit_id"), "issue": "fruit_too_close", "distance_m": d})
            if not f.get("model_path") or not Path(f["model_path"]).exists():
                issues.append({"frame_id": r.get("frame_id"), "fruit_id": f.get("fruit_id"), "issue": "missing_model_path"})
    if len(set(camera_positions)) != len(rows):
        issues.append({"issue": "orbit_camera_positions_not_unique"})
    report = {
        "samples": len(rows),
        "fruit_total": fruit_total,
        "visible_total": visible_total,
        "unique_model_ids": len(model_ids),
        "minimum_distance_m": min_dist,
        "orbit_camera_positions_vary": len(set(camera_positions)) > 1,
        "issues": issues,
        "workflow": "true_3d_fruit_model_xyz_orbit_scan",
        "execution_policy": "open_blender_gui_only",
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "orbit_scan_test2_verify_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if issues else 0)


if __name__ == "__main__":
    main()
