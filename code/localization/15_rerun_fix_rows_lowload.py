#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Low-load rerun for rows marked accepted=fix in review_index.

High-recall LocateAnything reruns can stall on dense orchard images. This script uses
bounded settings so the full fix batch completes and produces comparable outputs.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
REVIEW_FIX = WORKFLOW_DIR / "datasets" / "v1_reviewed" / "review_decision_reports" / "needs_fix_review.csv"
LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
SCRIPT = WORKFLOW_DIR / "scripts" / "03_run_locate_refine.py"
REPORT_DIR = WORKFLOW_DIR / "reports" / "fix_rerun_lowload_20260721"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DIR = LOC_DIR / f"_backup_before_fix_lowload_{time.strftime('%Y%m%d_%H%M%S')}"

SETTINGS = {
    "LA_WORKFLOW_MAX_SIDE": "640",
    "LA_WORKFLOW_MAX_QUERIES_PER_IMAGE": "1",
    "LA_WORKFLOW_MAX_NEW_TOKENS": "128",
}


def norm_id(raw):
    raw = str(raw or "").strip()
    return f"{int(raw):06d}" if raw.isdigit() else raw


def read_fix_rows():
    with REVIEW_FIX.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["image_id_norm"] = norm_id(r.get("image_id"))
    return rows


def backup_and_remove(ids):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    moved = []
    for image_id in ids:
        for name in [f"{image_id}.locate.json", f"{image_id}.locate.csv", f"{image_id}_refined_annotated.jpg"]:
            src = LOC_DIR / name
            if src.exists():
                dst = BACKUP_DIR / name
                shutil.move(str(src), str(dst))
                moved.append({"image_id": image_id, "from": str(src), "to": str(dst)})
    return moved


def main():
    if not REVIEW_FIX.exists():
        raise SystemExit(f"missing fix list: {REVIEW_FIX}")
    rows = read_fix_rows()
    ids = [r["image_id_norm"] for r in rows]
    moved = backup_and_remove(ids)
    manifest = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fix_count": len(ids),
        "ids": ids,
        "rows": rows,
        "backup_dir": str(BACKUP_DIR),
        "moved": moved,
        "settings": SETTINGS,
    }
    (REPORT_DIR / "fix_rerun_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "fix_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(SETTINGS)
    env["LA_WORKFLOW_ONLY_IDS"] = ",".join(ids)
    cmd = [sys.executable, str(SCRIPT)]
    print(json.dumps({"starting": cmd, "fix_count": len(ids), "backup_dir": str(BACKUP_DIR), "settings": SETTINGS}, ensure_ascii=False, indent=2), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(WORKFLOW_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    log_path = REPORT_DIR / "fix_rerun_console.log"
    with log_path.open("w", encoding="utf-8") as log:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    rc = proc.wait()
    result = {"returncode": rc, "console_log": str(log_path), "manifest": str(REPORT_DIR / "fix_rerun_manifest.json")}
    (REPORT_DIR / "fix_rerun_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if rc != 0:
        raise SystemExit(rc)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()
