#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean downloaded real-photo manifest by removing obvious non-photo / irrelevant images."""
import json
import re
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
PHOTO_DIR = WORKFLOW_DIR / "hard_cases" / "_vision_resized" / "real_photo_100"
MANIFEST = PHOTO_DIR / "real_photo_sources.jsonl"
CLEAN = PHOTO_DIR / "real_photo_sources_clean.jsonl"
REJECT = PHOTO_DIR / "real_photo_sources_rejected.jsonl"
REPORT = PHOTO_DIR / "clean_report.json"

BAD = re.compile(r"(png transparent|transparent images|pngall|clipart|icon|logo|vector|illustration|drawing|painting|cartoon|game|online|仙境|傳說|电竞|電子競技|toilet|sign|sticker|牛たん|yoshinoya|appcenter|bignox|wallpaper|ai generated|midjourney|stable diffusion|render|3d)", re.I)
PHOTO_HINT = re.compile(r"(photo|photograph|jpg|jpeg|stock photo|orchard|tree|vine|vineyard|bush|field|plant|fruit|apple|orange|pear|peach|grape|blueberr|strawberr|tomato|banana)", re.I)


def keep(rec):
    text = " ".join(str(rec.get(k, "")) for k in ["title", "image_url", "source_page", "description", "query"])
    if BAD.search(text):
        return False, "bad keyword"
    if not PHOTO_HINT.search(text):
        return False, "no photo/fruit hint"
    path = Path(rec.get("local_resized_path", ""))
    if not path.exists() or path.stat().st_size < 30_000:
        return False, "missing or too small"
    return True, "kept"


def main():
    clean, reject = [], []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ok, reason = keep(rec)
        rec["clean_decision"] = reason
        if ok:
            clean.append(rec)
        else:
            reject.append(rec)
    CLEAN.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean), encoding="utf-8")
    REJECT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reject), encoding="utf-8")
    report = {"input": len(clean) + len(reject), "kept": len(clean), "rejected": len(reject), "clean_manifest": str(CLEAN), "reject_manifest": str(REJECT)}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
