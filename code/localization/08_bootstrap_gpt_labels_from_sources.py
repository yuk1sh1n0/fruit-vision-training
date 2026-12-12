#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create workflow GPT-style label JSON for downloaded real photos.

This is a deterministic bootstrap labeler from curated source metadata, not a human-verified
vision label. The generated labels are intentionally marked need_human_review=true so they
enter the workflow as B/C pseudo-label candidates after LocateAnything refinement.
"""
import json
import re
import shutil
import time
from pathlib import Path

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
PHOTO_DIR = WORKFLOW_DIR / "hard_cases" / "_vision_resized" / "real_photo_100"
MANIFEST = PHOTO_DIR / "real_photo_sources_clean.jsonl"
MAX_ITEMS = 100
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
OUT_REPORT = PHOTO_DIR / "bootstrap_gpt_label_report.json"

ZH = {
    "apple": "苹果", "orange": "橙子/柑橘", "pear": "梨", "peach": "桃子",
    "grape": "葡萄", "blueberry": "蓝莓", "strawberry": "草莓", "tomato": "番茄",
    "banana": "香蕉", "fruit": "水果",
}
ALIASES = {
    "apple": ["apple", "red apple", "green apple", "apples on tree", "苹果"],
    "orange": ["orange", "citrus", "orange fruit", "oranges on tree", "橙子", "柑橘"],
    "pear": ["pear", "asian pear", "pears on tree", "梨"],
    "peach": ["peach", "nectarine", "peaches on tree", "桃子"],
    "grape": ["grape", "grapes", "grape cluster", "grapes on vine", "葡萄"],
    "blueberry": ["blueberry", "blueberries", "blueberries on bush", "蓝莓"],
    "strawberry": ["strawberry", "strawberries", "strawberry plant", "草莓"],
    "tomato": ["tomato", "tomatoes", "tomatoes on plant", "番茄", "西红柿"],
    "banana": ["banana", "bananas", "banana bunch", "香蕉"],
    "fruit": ["fruit", "visible fruit", "orchard fruit", "水果"],
}


def infer_label(rec):
    label = rec.get("source_label") or "fruit"
    text = " ".join([rec.get("title", ""), rec.get("description", ""), rec.get("image_url", "")]).lower()
    for key in ["blueberry", "strawberry", "apple", "orange", "pear", "peach", "grape", "tomato", "banana"]:
        if key in label.lower() or key in text or (key == "grape" and "vineyard" in text) or (key == "orange" and "citrus" in text):
            return key
    return "fruit"


def quality_from_meta(rec):
    w = rec.get("resized_size", {}).get("width") or 0
    h = rec.get("resized_size", {}).get("height") or 0
    title = (rec.get("title", "") + " " + rec.get("description", "")).lower()
    return {
        "blur": "unknown",
        "occlusion": "medium" if any(x in title for x in ["tree", "bush", "vine", "orchard", "field"]) else "low",
        "lighting": "unknown",
        "background_complexity": "high" if any(x in title for x in ["orchard", "tree", "bush", "vineyard", "field"]) else "medium",
        "watermark": "unknown",
        "width": w,
        "height": h,
    }


def count_estimate(label):
    if label in {"blueberry", "grape", "strawberry"}:
        return "multiple visible fruits; count requires LocateAnything and human review"
    if label in {"apple", "orange", "pear", "peach", "tomato"}:
        return "one or more visible fruits; count requires LocateAnything and human review"
    return "unknown; requires LocateAnything and human review"


def make_queries(label):
    if label == "fruit":
        return ["visible fruit", "orchard fruit"]
    specific = ALIASES[label][0]
    if label in {"apple", "orange", "pear", "peach"}:
        return [specific, f"visible {specific}s on tree", f"all visible {specific}s"]
    if label == "grape":
        return ["grape", "grapes on vine", "all visible grapes"]
    if label == "blueberry":
        return ["blueberry", "blueberries on bush", "all visible blueberries"]
    if label == "strawberry":
        return ["strawberry", "strawberries on plant", "all visible strawberries"]
    if label == "tomato":
        return ["tomato", "tomatoes on plant", "all visible tomatoes"]
    if label == "banana":
        return ["banana", "banana bunch", "all visible bananas"]
    return [specific]


def main():
    if not MANIFEST.exists():
        raise SystemExit(f"missing manifest: {MANIFEST}")
    GPT_DIR.mkdir(parents=True, exist_ok=True)
    made = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines()[:MAX_ITEMS]:
        if not line.strip():
            continue
        rec = json.loads(line)
        image_id = rec["image_id"]
        label = infer_label(rec)
        img = Path(rec["local_resized_path"])
        if not img.exists():
            continue
        target_img = GPT_DIR / img.name
        if not target_img.exists():
            shutil.copy2(img, target_img)
        gpt = {
            "schema_version": "1.0",
            "image_id": image_id,
            "image": img.name,
            "gpt_model": "bootstrap_from_real_photo_source_metadata; not human verified",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "annotation_granularity": "single individual object; grapes/blueberries also counted per berry when feasible",
            "image_quality": quality_from_meta(rec),
            "objects": [{
                "object_id": "obj_001",
                "zh_name": ZH.get(label, label),
                "en_name": label,
                "canonical_label": label,
                "aliases": ALIASES.get(label, [label]),
                "is_target_object": label != "fruit",
                "visual_description": f"real photo source suggests visible {label}; verify visually before A-grade use",
                "rough_location": "unknown / multiple locations",
                "count_estimate": count_estimate(label),
                "confidence": 0.62 if label != "fruit" else 0.45,
                "need_human_review": True,
            }] if label != "fruit" else [],
            "locateanything_queries": make_queries(label) if label != "fruit" else ["visible fruit", "orchard fruit"],
            "caption": f"A real photograph likely containing {label} or orchard fruit. Source: {rec.get('source_page')}",
            "training_value": "medium",
            "recommended_action": "run_locate_refine" if label != "fruit" else "review_or_run_generic_refine",
            "source_photo": rec,
            "notes": "Bootstrapped from Wikimedia Commons source metadata. This is not an AI-generated image, but labels require review.",
        }
        (GPT_DIR / f"{image_id}.gpt.json").write_text(json.dumps(gpt, ensure_ascii=False, indent=2), encoding="utf-8")
        made.append({"image_id": image_id, "label": label, "image": img.name})
    report = {"count": len(made), "items": made, "gpt_dir": str(GPT_DIR)}
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(made), "gpt_dir": str(GPT_DIR), "report": str(OUT_REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
