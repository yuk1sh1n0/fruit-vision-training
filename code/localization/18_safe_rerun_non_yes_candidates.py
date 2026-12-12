#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Safe rerun non-YES review rows one by one.

For each accepted!=yes row:
1) temporarily override GPT locate queries from review notes;
2) remove current locate_refined outputs for this image only;
3) run 03_run_locate_refine.py for this image only;
4) move newly generated outputs into a candidate folder;
5) restore the previous locate_refined outputs immediately;
6) after all images, conservatively apply only candidates that clearly improve.

This prevents bad reruns from overwriting the reviewed baseline.
"""
import csv, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
from collections import Counter

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
REVIEW_INDEX = WORKFLOW_DIR / "reports" / "review_index.csv"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
SCRIPT = WORKFLOW_DIR / "scripts" / "03_run_locate_refine.py"
REPORT_DIR = WORKFLOW_DIR / "reports" / f"safe_non_yes_candidate_rerun_{time.strftime('%Y%m%d_%H%M%S')}"
CAND_DIR = REPORT_DIR / "candidate_locate_refined"
BACKUP_LOC = REPORT_DIR / "backup_locate_refined_before_each_rerun"
BACKUP_GPT = REPORT_DIR / "backup_gpt_json_before_query_override"

SETTINGS = {
    # Safer than the killed run: smaller image, fewer queries, less chance of stall/regression.
    "LA_WORKFLOW_MAX_SIDE": "800",
    "LA_WORKFLOW_MAX_QUERIES_PER_IMAGE": "2",
    "LA_WORKFLOW_MAX_NEW_TOKENS": "384",
}

CANONICAL = [
    "apple", "orange", "pear", "grape", "blueberry", "strawberry", "peach", "tomato",
    "banana", "plum", "apricot", "cherry", "raspberry", "blackberry", "mango", "pineapple",
    "watermelon", "melon", "kiwi", "pomegranate", "fig", "avocado", "papaya", "dragon fruit",
    "persimmon", "lychee", "longan", "guava", "lemon", "eggplant", "onion", "pepper", "zucchini"
]
ALIASES = {"cherry tomato":"tomato", "red bell pepper":"pepper", "bell pepper":"pepper", "berries":"blueberry", "berry":"blueberry"}


def norm_id(raw):
    raw = str(raw or "").strip()
    return f"{int(raw):06d}" if raw.isdigit() else raw


def load_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def parse_counts(text):
    try:
        return json.loads(text or "{}")
    except Exception:
        return {}


def labels_from_text(text):
    t = (text or "").lower().replace("_", " ")
    labels = []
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
            for lab in labels_from_text(str(obj.get(key) or "")):
                if lab not in labels:
                    labels.append(lab)
    for q in gpt.get("locateanything_queries", []) or []:
        for lab in labels_from_text(str(q)):
            if lab not in labels:
                labels.append(lab)
    return labels


def plural(label):
    irregular = {"tomato":"tomatoes", "cherry":"cherries"}
    if label in irregular: return irregular[label]
    if label.endswith("s"): return label
    if label.endswith("ch") or label.endswith("sh"): return label + "es"
    if label.endswith("y"): return label[:-1] + "ies"
    return label + "s"


def dominant_labels(row, gpt):
    note = row.get("notes", "") or ""
    labels = []
    m = re.search(r"wrong class:\s*([a-z ]+)\s+should be\s+([a-z ]+)", note.lower())
    if m:
        for lab in labels_from_text(m.group(2)):
            if lab not in labels: labels.append(lab)
    for lab in labels_from_text(note):
        if lab not in labels: labels.append(lab)
    counts = parse_counts(row.get("category_counts"))
    for lab, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
        lab = str(lab).strip().lower()
        if lab in CANONICAL and lab not in labels:
            labels.append(lab)
    for lab in labels_from_gpt(gpt):
        if lab not in labels: labels.append(lab)
    return labels[:4]


def build_queries(row, gpt):
    note = row.get("notes", "") or ""
    nl = note.lower()
    labs = dominant_labels(row, gpt) or ["fruit"]
    q = []
    def add(x):
        x = re.sub(r"\s+", " ", x.strip())
        if x and x not in q: q.append(x)
    main = labs[0]
    pl = plural(main)
    if len(labs) >= 2 and "wrong class" not in nl:
        add("</c>".join(labs[:3]))
    if "no result" in nl or str(row.get("detected_count", "")).strip() in {"0", ""}:
        add(f"all visible {pl}")
        add(main)
    elif "too large" in nl:
        add(f"individual {main}, tight bounding boxes")
        add(f"small visible {pl}, one box per object")
    elif "wrong class" in nl:
        add(main)
        add(f"all visible {pl}, correct class only")
    else:
        add(main)
    if "right" in nl:
        add(f"all visible {pl} on the right side of the tree")
    if "left" in nl:
        add(f"all visible {pl} on the left side of the tree")
    if "shadow" in nl or "dark" in nl:
        add(f"{pl} in dark shadow areas")
    if "miss" in nl or "missing" in nl or "incomplete" in nl or "不完整" in nl or "没被识别" in nl:
        add(f"all visible {pl}, including small and partially occluded ones")
    for oldq in gpt.get("locateanything_queries", []) or []:
        if len(q) >= 4: break
        oq = str(oldq)
        if any(lab in oq.lower() for lab in labs): add(oq)
    return q[:4], labs


def output_names(image_id):
    return [f"{image_id}.locate.json", f"{image_id}.locate.csv", f"{image_id}_refined_annotated.jpg"]


def copy_if_exists(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def move_if_exists(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists(): dst.unlink()
        shutil.move(str(src), str(dst))
        return True
    return False


def read_rows():
    rows = list(csv.DictReader(REVIEW_INDEX.open("r", encoding="utf-8-sig", newline="")))
    selected = []
    for r in rows:
        acc = (r.get("accepted") or "").strip().lower()
        if acc != "yes":
            r["image_id_norm"] = norm_id(r.get("image_id"))
            r["accepted_norm"] = acc or "blank"
            selected.append(r)
    return selected


def count_from_json(path):
    data = load_json(path, {}) or {}
    return int(data.get("num_detections") or 0), data.get("category_counts") or {}, data.get("status")


def decision(row, old_count, new_count, new_counts, labels):
    note = (row.get("notes") or "").lower()
    acc = (row.get("accepted") or "").strip().lower()
    # no result: any nonzero is clear improvement.
    if "no result" in note or old_count == 0:
        return new_count > 0, "old_no_result_new_nonzero" if new_count > 0 else "still_zero"
    # wrong class: target class must appear.
    if "wrong class" in note:
        ok = any(l in new_counts and new_counts.get(l,0) > 0 for l in labels)
        return ok, "target_class_present" if ok else "target_class_absent"
    # missed/incomplete: only overwrite when count improves.
    if any(k in note for k in ["miss", "missing", "incomplete", "不完整", "没被识别"]):
        ok = new_count > old_count
        return ok, "count_improved" if ok else "count_not_improved"
    # boxes too large: accept only if it did not collapse to zero and count is not worse.
    if "too large" in note or "box" in note:
        ok = new_count >= old_count and new_count > 0
        return ok, "box_case_nonworse_count" if ok else "box_case_worse_or_zero"
    return False, "manual_review_required"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_LOC.mkdir(parents=True, exist_ok=True)
    BACKUP_GPT.mkdir(parents=True, exist_ok=True)
    selected = read_rows()
    print(json.dumps({"selected_count": len(selected), "counts": Counter(r['accepted_norm'] for r in selected), "settings": SETTINGS, "report_dir": str(REPORT_DIR)}, ensure_ascii=False, indent=2), flush=True)

    manifest = []
    compare = []
    applied = []
    failed = []
    env = os.environ.copy(); env.update(SETTINGS)

    for idx, row in enumerate(selected, 1):
        image_id = row["image_id_norm"]
        gp = GPT_DIR / f"{image_id}.gpt.json"
        if not gp.exists():
            failed.append({"image_id": image_id, "error": "missing_gpt_json"})
            continue
        gpt = load_json(gp, {}) or {}
        queries, labels = build_queries(row, gpt)
        old_json = LOC_DIR / f"{image_id}.locate.json"
        old_count, old_counts, old_status = count_from_json(old_json) if old_json.exists() else (0, {}, "missing")

        # backup current loc + gpt
        copy_if_exists(gp, BACKUP_GPT / gp.name)
        for name in output_names(image_id):
            copy_if_exists(LOC_DIR / name, BACKUP_LOC / name)
            if (LOC_DIR / name).exists():
                (LOC_DIR / name).unlink()

        tmp = json.loads(json.dumps(gpt, ensure_ascii=False))
        tmp["locateanything_queries_before_safe_non_yes_rerun"] = gpt.get("locateanything_queries", [])
        tmp["locateanything_queries"] = queries
        tmp["safe_non_yes_rerun_review"] = {"accepted": row.get("accepted",""), "notes": row.get("notes",""), "old_detected_count": row.get("detected_count",""), "derived_labels": labels}
        gp.write_text(json.dumps(tmp, ensure_ascii=False, indent=2), encoding="utf-8")

        env["LA_WORKFLOW_ONLY_IDS"] = image_id
        log_path = REPORT_DIR / f"{idx:03d}_{image_id}.log"
        print(f"[{idx}/{len(selected)}] rerun {image_id} old={old_count} labels={labels} queries={queries}", flush=True)
        proc = subprocess.run([sys.executable, str(SCRIPT)], cwd=str(WORKFLOW_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        log_path.write_text(proc.stdout, encoding="utf-8")

        # restore GPT immediately
        if (BACKUP_GPT / gp.name).exists(): shutil.copy2(BACKUP_GPT / gp.name, gp)

        cand_sub = CAND_DIR / image_id
        generated = []
        for name in output_names(image_id):
            if move_if_exists(LOC_DIR / name, cand_sub / name): generated.append(name)
        # restore old current outputs immediately
        for name in output_names(image_id):
            copy_if_exists(BACKUP_LOC / name, LOC_DIR / name)

        if proc.returncode != 0 or not (cand_sub / f"{image_id}.locate.json").exists():
            failed.append({"image_id": image_id, "returncode": proc.returncode, "generated": generated, "log": str(log_path)})
            print(f"  !! failed rc={proc.returncode}", flush=True)
            continue

        new_count, new_counts, new_status = count_from_json(cand_sub / f"{image_id}.locate.json")
        ok, reason = decision(row, old_count, new_count, new_counts, labels)
        rec = {"image_id": image_id, "accepted": row.get("accepted",""), "old_count": old_count, "new_count": new_count, "old_counts": old_counts, "new_counts": new_counts, "notes": row.get("notes",""), "labels": labels, "queries": queries, "auto_apply": ok, "decision_reason": reason, "candidate_dir": str(cand_sub), "log": str(log_path)}
        compare.append(rec)
        print(f"  -> new={new_count} {new_counts} decision={ok} {reason}", flush=True)
        if ok:
            for name in output_names(image_id):
                copy_if_exists(cand_sub / name, LOC_DIR / name)
            applied.append(rec)

    # write reports
    (REPORT_DIR / "manifest.json").write_text(json.dumps({"settings": SETTINGS, "selected_count": len(selected), "applied_count": len(applied), "failed_count": len(failed)}, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "comparison.json").write_text(json.dumps(compare, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "failed.json").write_text(json.dumps(failed, ensure_ascii=False, indent=2), encoding="utf-8")
    with (REPORT_DIR / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["image_id","accepted","old_count","new_count","auto_apply","decision_reason","notes","labels","old_counts","new_counts","candidate_dir","log"]
        w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
        for r in compare:
            w.writerow({k: json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (dict,list)) else r.get(k, "") for k in fieldnames})
    print(json.dumps({"done": True, "report_dir": str(REPORT_DIR), "candidate_dir": str(CAND_DIR), "compared": len(compare), "applied": len(applied), "failed": len(failed)}, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()
