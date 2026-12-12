#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rerun selected review_index fix rows using note-derived LocateAnything queries.

This is intentionally scoped to a small ID list. It backs up current locate_refined
outputs and the selected GPT json files, injects temporary query overrides, runs the
normal refine script, then restores the GPT json files so only locate_refined outputs
change.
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
REVIEW_INDEX = WORKFLOW_DIR / "reports" / "review_index.csv"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
SCRIPT = WORKFLOW_DIR / "scripts" / "03_run_locate_refine.py"
REPORT_DIR = WORKFLOW_DIR / "reports" / f"selected_note_rerun_{time.strftime('%Y%m%d_%H%M%S')}"
SELECTED_IDS = [
    "real_0008",
    "real_0009",
    "real_0020",
    "real_0038",
    "real_0039",
    "real_0047",
    "real_0040",
]

# Keep this bounded enough for RTX 5060 while still giving the model a second chance.
SETTINGS = {
    "LA_WORKFLOW_MAX_SIDE": "960",
    "LA_WORKFLOW_MAX_QUERIES_PER_IMAGE": "3",
    "LA_WORKFLOW_MAX_NEW_TOKENS": "512",
}


def read_review_rows():
    rows = {}
    with REVIEW_INDEX.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("image_id") in SELECTED_IDS:
                rows[row["image_id"]] = row
    missing = [x for x in SELECTED_IDS if x not in rows]
    if missing:
        raise SystemExit(f"missing rows in review_index: {missing}")
    return rows


def label_from_row(row):
    counts = row.get("category_counts") or "{}"
    try:
        parsed = json.loads(counts)
        if parsed:
            return max(parsed.items(), key=lambda kv: kv[1])[0]
    except Exception:
        pass
    note = (row.get("notes") or "").lower()
    for label in ["orange", "apple", "pear", "plum", "peach", "blueberry", "grape"]:
        if label in note:
            return label
    return "fruit"


def note_queries(label, note):
    note_l = (note or "").lower()
    plural = label + "s" if not label.endswith("s") else label
    queries = [label]
    if "right" in note_l:
        queries.append(f"{plural} on the right side of the tree")
    if "left" in note_l:
        queries.append(f"{plural} on the left side of the tree")
    if "center" in note_l:
        queries.append(f"{plural} in the center")
    if "tree" in note_l and not any("tree" in q for q in queries):
        queries.append(f"visible {plural} on tree")
    if "shadow" in note_l or "dark" in note_l:
        queries.append(f"{plural} in dark shadow areas")
    if "incomplete" in note_l or "missing" in note_l:
        queries.append(f"all visible {plural}, including small and partially occluded ones")
    # Deduplicate and cap to 4 before 03_run_locate_refine applies its env cap.
    out = []
    for q in queries:
        if q not in out:
            out.append(q)
    return out[:4]


def copy_backup(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    backup_loc = REPORT_DIR / "backup_locate_refined_before_overwrite"
    backup_gpt = REPORT_DIR / "backup_gpt_json_before_query_override"
    rows = read_review_rows()

    query_manifest = []
    removed = []
    gpt_backups = []
    for image_id in SELECTED_IDS:
        row = rows[image_id]
        label = label_from_row(row)
        queries = note_queries(label, row.get("notes", ""))
        gp = GPT_DIR / f"{image_id}.gpt.json"
        if not gp.exists():
            raise SystemExit(f"missing GPT json: {gp}")
        copy_backup(gp, backup_gpt / gp.name)
        gpt_backups.append(str(backup_gpt / gp.name))
        data = json.loads(gp.read_text(encoding="utf-8"))
        data["locateanything_queries_before_selected_note_rerun"] = data.get("locateanything_queries", [])
        data["locateanything_queries"] = queries
        data["selected_note_rerun_note"] = row.get("notes", "")
        gp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        query_manifest.append({"image_id": image_id, "label": label, "notes": row.get("notes", ""), "queries": queries})

        for name in [f"{image_id}.locate.json", f"{image_id}.locate.csv", f"{image_id}_refined_annotated.jpg"]:
            src = LOC_DIR / name
            copy_backup(src, backup_loc / name)
            if src.exists():
                src.unlink()
                removed.append(str(src))

    (REPORT_DIR / "query_manifest.json").write_text(json.dumps(query_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "removed_outputs.json").write_text(json.dumps(removed, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.update(SETTINGS)
    env["LA_WORKFLOW_ONLY_IDS"] = ",".join(SELECTED_IDS)
    cmd = [sys.executable, str(SCRIPT)]
    log_path = REPORT_DIR / "console.log"
    print(json.dumps({"selected_ids": SELECTED_IDS, "settings": SETTINGS, "report_dir": str(REPORT_DIR)}, ensure_ascii=False, indent=2), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(WORKFLOW_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    with log_path.open("w", encoding="utf-8") as log:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    rc = proc.wait()

    # Restore GPT json files so the only durable changed artifacts are locate_refined outputs.
    for image_id in SELECTED_IDS:
        gp = GPT_DIR / f"{image_id}.gpt.json"
        bak = backup_gpt / gp.name
        if bak.exists():
            shutil.copy2(bak, gp)

    summary = {"returncode": rc, "selected_ids": SELECTED_IDS, "settings": SETTINGS, "report_dir": str(REPORT_DIR), "console_log": str(log_path)}
    (REPORT_DIR / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
