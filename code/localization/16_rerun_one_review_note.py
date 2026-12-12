#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rerun one selected LocateAnything image with temporary query override."""
import csv, json, os, shutil, subprocess, sys, time
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
REVIEW_INDEX = WORKFLOW_DIR / "reports" / "review_index.csv"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
SCRIPT = WORKFLOW_DIR / "scripts" / "03_run_locate_refine.py"

QUERY_OVERRIDES = {
    "real_0008": ["orange"],
    "real_0009": ["orange", "all visible oranges on the right side of the tree"],
    "real_0020": ["all visible oranges on the right side of the tree"],
    "real_0038": ["apple", "all visible apples on the right side of the tree"],
    "real_0039": ["apple", "all visible apples on the right side of the tree", "apples in dark shadow areas"],
    "real_0047": ["apple", "complete apple boxes"],
    "real_0040": ["apple", "all visible apples on the right side of the tree", "apples in dark shadow areas"],
}


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: 16_rerun_one_review_note.py IMAGE_ID")
    image_id = sys.argv[1]
    if image_id not in QUERY_OVERRIDES:
        raise SystemExit(f"no query override for {image_id}")
    report_dir = WORKFLOW_DIR / "reports" / f"selected_single_rerun_{image_id}_{time.strftime('%Y%m%d_%H%M%S')}"
    report_dir.mkdir(parents=True, exist_ok=True)
    backup_loc = report_dir / "backup_locate_refined_before_overwrite"
    backup_gpt = report_dir / "backup_gpt_json_before_query_override"
    backup_loc.mkdir(parents=True, exist_ok=True)
    backup_gpt.mkdir(parents=True, exist_ok=True)

    gp = GPT_DIR / f"{image_id}.gpt.json"
    if not gp.exists():
        raise SystemExit(f"missing GPT json: {gp}")
    shutil.copy2(gp, backup_gpt / gp.name)
    data = json.loads(gp.read_text(encoding="utf-8"))
    data["locateanything_queries_before_selected_single_rerun"] = data.get("locateanything_queries", [])
    data["locateanything_queries"] = QUERY_OVERRIDES[image_id]
    gp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    for suffix in [".locate.json", ".locate.csv", "_refined_annotated.jpg"]:
        name = f"{image_id}{suffix}"
        src = LOC_DIR / name
        if src.exists():
            shutil.copy2(src, backup_loc / name)
            src.unlink()

    env = os.environ.copy()
    env["LA_WORKFLOW_ONLY_IDS"] = image_id
    env["LA_WORKFLOW_MAX_SIDE"] = "800"
    env["LA_WORKFLOW_MAX_QUERIES_PER_IMAGE"] = "2"
    env["LA_WORKFLOW_MAX_NEW_TOKENS"] = "384"
    cmd = [sys.executable, str(SCRIPT)]
    log_path = report_dir / "console.log"
    print(json.dumps({"image_id": image_id, "queries": QUERY_OVERRIDES[image_id], "report_dir": str(report_dir)}, ensure_ascii=False, indent=2), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(WORKFLOW_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    with log_path.open("w", encoding="utf-8") as log:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line); log.flush()
    rc = proc.wait()
    shutil.copy2(backup_gpt / gp.name, gp)
    result = {"returncode": rc, "image_id": image_id, "report_dir": str(report_dir), "console_log": str(log_path)}
    out_json = LOC_DIR / f"{image_id}.locate.json"
    if out_json.exists():
        try:
            result["new_count"] = json.loads(out_json.read_text(encoding="utf-8")).get("num_detections")
        except Exception:
            pass
    (report_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if rc != 0:
        # Restore old result on failure.
        for suffix in [".locate.json", ".locate.csv", "_refined_annotated.jpg"]:
            name = f"{image_id}{suffix}"
            bak = backup_loc / name
            if bak.exists():
                shutil.copy2(bak, LOC_DIR / name)
        raise SystemExit(rc)

if __name__ == "__main__":
    main()
