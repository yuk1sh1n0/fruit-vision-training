#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rerun all review_index rows whose accepted != yes.

Purpose:
- User has completed the full review table.
- Existing locate_refined outputs have already been backed up to `first all 726`.
- This script overwrites only non-YES rows in hard_cases/locate_refined.
- Query overrides are generated from user review notes plus existing GPT labels/counts.
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from collections import Counter

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
REVIEW_INDEX = WORKFLOW_DIR / "reports" / "review_index.csv"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
SCRIPT = WORKFLOW_DIR / "scripts" / "03_run_locate_refine.py"
REPORT_DIR = WORKFLOW_DIR / "reports" / f"all_non_yes_rerun_{time.strftime('%Y%m%d_%H%M%S')}"

# Balanced settings: stronger than old low-load rerun, but bounded enough for RTX 5060.
SETTINGS = {
    "LA_WORKFLOW_MAX_SIDE": "960",
    "LA_WORKFLOW_MAX_QUERIES_PER_IMAGE": "3",
    "LA_WORKFLOW_MAX_NEW_TOKENS": "512",
}

CANONICAL = [
    "apple", "orange", "pear", "grape", "blueberry", "strawberry", "peach", "tomato",
    "banana", "plum", "apricot", "cherry", "raspberry", "blackberry", "mango", "pineapple",
    "watermelon", "melon", "kiwi", "pomegranate", "fig", "avocado", "papaya", "dragon fruit",
    "persimmon", "lychee", "longan", "guava", "lemon", "eggplant", "onion", "pepper", "zucchini"
]
ALIASES = {
    "cherry tomato": "tomato",
    "red bell pepper": "pepper",
    "bell pepper": "pepper",
    "berries": "blueberry",
    "berry": "blueberry",
    "grapes": "grape",
    "apples": "apple",
    "oranges": "orange",
    "pears": "pear",
    "tomatoes": "tomato",
}


def norm_id(raw):
    raw = str(raw or "").strip()
    return f"{int(raw):06d}" if raw.isdigit() else raw


def safe_load_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def parse_counts(text):
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        return {}


def labels_from_text(text):
    t = (text or "").lower()
    labels = []
    # phrase aliases first
    for phrase, lab in ALIASES.items():
        if phrase in t and lab not in labels:
            labels.append(lab)
    for lab in CANONICAL:
        if re.search(r"\b" + re.escape(lab) + r"s?\b", t) and lab not in labels:
            labels.append(lab)
    return labels


def labels_from_gpt(gpt):
    labels = []
    for obj in gpt.get("objects", []) or []:
        for key in ["canonical_label", "label", "name", "category"]:
            val = str(obj.get(key) or "").strip().lower().replace("_", " ")
            if val:
                for lab in labels_from_text(val):
                    if lab not in labels:
                        labels.append(lab)
                if val in CANONICAL and val not in labels:
                    labels.append(val)
    for q in gpt.get("locateanything_queries", []) or []:
        for lab in labels_from_text(q):
            if lab not in labels:
                labels.append(lab)
    return labels


def dominant_labels(row, gpt):
    note = row.get("notes", "") or ""
    labels = []

    # Explicit correction has highest priority: "orange should be pear" -> pear.
    m = re.search(r"wrong class:\s*([a-z ]+)\s+should be\s+([a-z ]+)", note.lower())
    if m:
        for lab in labels_from_text(m.group(2)):
            if lab not in labels:
                labels.append(lab)

    for lab in labels_from_text(note):
        if lab not in labels:
            labels.append(lab)

    counts = parse_counts(row.get("category_counts"))
    if counts:
        for lab, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
            lab = str(lab).strip().lower()
            if lab in CANONICAL and lab not in labels:
                labels.append(lab)

    for lab in labels_from_gpt(gpt):
        if lab not in labels:
            labels.append(lab)

    return labels[:4]


def plural(label):
    irregular = {"tomato": "tomatoes", "cherry": "cherries"}
    if label in irregular:
        return irregular[label]
    if label.endswith("s"):
        return label
    if label.endswith("ch") or label.endswith("sh"):
        return label + "es"
    if label.endswith("y"):
        return label[:-1] + "ies"
    return label + "s"


def build_queries(row, gpt):
    note = row.get("notes", "") or ""
    note_l = note.lower()
    labs = dominant_labels(row, gpt)
    if not labs:
        labs = ["fruit"]

    queries = []
    def addq(q):
        q = re.sub(r"\s+", " ", q.strip())
        if q and q not in queries:
            queries.append(q)

    # If multiple categories are expected, the combined query helps mixed-object images.
    if len(labs) >= 2:
        addq("</c>".join(labs[:4]))

    main = labs[0]
    pl = plural(main)

    if "no result" in note_l or str(row.get("detected_count", "")).strip() in {"0", ""}:
        addq(f"all visible {pl}")
        if len(labs) >= 2:
            addq("all visible " + ", ".join(plural(x) for x in labs[:3]))
        addq(main)
    elif "too large" in note_l or "large" in note_l:
        addq(f"individual {main}, tight bounding boxes")
        addq(f"small visible {pl}, one box per object")
        addq(main)
    elif "wrong class" in note_l:
        addq(main)
        addq(f"all visible {pl}, correct class only")
    else:
        addq(main)

    if "right" in note_l:
        addq(f"{pl} on the right side")
        addq(f"all visible {pl} on the right side of the tree")
    if "left" in note_l:
        addq(f"{pl} on the left side")
        addq(f"all visible {pl} on the left side of the tree")
    if "tree" in note_l and not any("tree" in q for q in queries):
        addq(f"visible {pl} on the tree")
    if "shadow" in note_l or "dark" in note_l:
        addq(f"{pl} in dark shadow areas")
    if "miss" in note_l or "missing" in note_l or "incomplete" in note_l or "不完整" in note_l or "没被识别" in note_l:
        addq(f"all visible {pl}, including small and partially occluded ones")
    if "cherry tomato" in note_l and "tomato" not in labs:
        addq("cherry tomatoes")

    # Preserve one original query if it adds useful wording.
    for q in gpt.get("locateanything_queries", []) or []:
        q_l = str(q).lower()
        if any(l in q_l for l in labs) and len(queries) < 5:
            addq(str(q))

    return queries[:5], labs


def read_rows():
    with REVIEW_INDEX.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    selected = []
    for r in rows:
        acc = (r.get("accepted") or "").strip().lower()
        if acc != "yes":
            r["image_id_norm"] = norm_id(r.get("image_id"))
            r["accepted_norm"] = acc or "blank"
            selected.append(r)
    return rows, selected


def copy_backup(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def main():
    if not REVIEW_INDEX.exists():
        raise SystemExit(f"missing review index: {REVIEW_INDEX}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    backup_loc = REPORT_DIR / "backup_locate_refined_before_overwrite"
    backup_gpt = REPORT_DIR / "backup_gpt_json_before_query_override"
    rows, selected = read_rows()
    ids = [r["image_id_norm"] for r in selected]

    manifest = []
    removed = []
    missing_gpt = []
    for row in selected:
        image_id = row["image_id_norm"]
        gp = GPT_DIR / f"{image_id}.gpt.json"
        if not gp.exists():
            missing_gpt.append(image_id)
            continue
        copy_backup(gp, backup_gpt / gp.name)
        gpt = safe_load_json(gp, {}) or {}
        queries, labels = build_queries(row, gpt)
        new_gpt = json.loads(json.dumps(gpt, ensure_ascii=False))
        new_gpt["locateanything_queries_before_all_non_yes_rerun"] = gpt.get("locateanything_queries", [])
        new_gpt["locateanything_queries"] = queries
        new_gpt["all_non_yes_rerun_review"] = {
            "accepted": row.get("accepted", ""),
            "notes": row.get("notes", ""),
            "old_detected_count": row.get("detected_count", ""),
            "old_category_counts": row.get("category_counts", ""),
            "derived_labels": labels,
        }
        gp.write_text(json.dumps(new_gpt, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({
            "image_id": image_id,
            "image": row.get("image"),
            "accepted": row.get("accepted", ""),
            "old_detected_count": row.get("detected_count", ""),
            "notes": row.get("notes", ""),
            "labels": labels,
            "queries": queries,
        })
        for name in [f"{image_id}.locate.json", f"{image_id}.locate.csv", f"{image_id}_refined_annotated.jpg"]:
            src = LOC_DIR / name
            copy_backup(src, backup_loc / name)
            if src.exists():
                src.unlink()
                removed.append(str(src))

    if missing_gpt:
        raise SystemExit(f"missing GPT json for ids: {missing_gpt}")

    (REPORT_DIR / "query_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "removed_outputs.json").write_text(json.dumps(removed, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "selected_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(SETTINGS)
    env["LA_WORKFLOW_ONLY_IDS"] = ",".join(ids)
    cmd = [sys.executable, str(SCRIPT)]
    log_path = REPORT_DIR / "console.log"
    start_summary = {
        "selected_count": len(ids),
        "accepted_counts": Counter(r["accepted_norm"] for r in selected),
        "settings": SETTINGS,
        "report_dir": str(REPORT_DIR),
        "script": str(SCRIPT),
    }
    print(json.dumps(start_summary, ensure_ascii=False, indent=2), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(WORKFLOW_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    with log_path.open("w", encoding="utf-8") as log:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    rc = proc.wait()

    # Restore GPT json files so durable output changes are only locate_refined artifacts.
    for row in selected:
        image_id = row["image_id_norm"]
        gp = GPT_DIR / f"{image_id}.gpt.json"
        bak = backup_gpt / gp.name
        if bak.exists():
            shutil.copy2(bak, gp)

    results = []
    for row in selected:
        image_id = row["image_id_norm"]
        out_json = LOC_DIR / f"{image_id}.locate.json"
        item = {"image_id": image_id, "accepted": row.get("accepted", ""), "old_detected_count": row.get("detected_count", ""), "notes": row.get("notes", "")}
        if out_json.exists():
            data = safe_load_json(out_json, {}) or {}
            item["new_detected_count"] = data.get("num_detections")
            item["new_category_counts"] = data.get("category_counts")
            item["status"] = data.get("status")
        else:
            item["error"] = "missing output json"
        results.append(item)
    result = {
        "returncode": rc,
        "selected_count": len(ids),
        "settings": SETTINGS,
        "report_dir": str(REPORT_DIR),
        "console_log": str(log_path),
        "results": results,
    }
    (REPORT_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
