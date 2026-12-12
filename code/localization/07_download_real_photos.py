#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download 100 real fruit/orchard photos from Wikimedia Commons.

The script stores resized JPEGs under hard_cases/_vision_resized/real_photo_100,
copies workflow-ready images into hard_cases/gpt_labeled, and writes a source manifest.
It uses Commons file pages and imageinfo metadata so every image has a traceable source.
"""
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageOps

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
TARGET_DIR = WORKFLOW_DIR / "hard_cases" / "_vision_resized" / "real_photo_100"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
MANIFEST = TARGET_DIR / "real_photo_sources.jsonl"
SUMMARY = TARGET_DIR / "download_report.json"
MAX_SIDE = 1280
TARGET_COUNT = 100
USER_AGENT = "HermesFruitWorkflow/1.0 (real photo dataset curation)"

QUERIES = [
    ("apple", "apple orchard fruit photograph -illustration -drawing -painting"),
    ("apple", "red apples on tree photograph orchard"),
    ("orange", "orange tree fruit photograph orchard"),
    ("orange", "citrus orchard oranges photograph"),
    ("pear", "pear tree fruit photograph orchard"),
    ("peach", "peach orchard fruit photograph"),
    ("grape", "grape vineyard fruit photograph"),
    ("grape", "grapes on vine close up photograph"),
    ("blueberry", "blueberry bush fruit photograph"),
    ("strawberry", "strawberry field fruit photograph"),
    ("tomato", "tomato plant fruit photograph"),
    ("banana", "banana plantation fruit photograph"),
    ("fruit", "mixed fruit trees orchard photograph"),
]

BAD_WORDS = re.compile(r"\b(ai generated|generative|midjourney|stable diffusion|dall.?e|illustration|drawing|painting|render|cgi|vector|clipart|logo|map|diagram|screenshot)\b", re.I)


def commons_search(query, limit=50):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": query,
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1280",
    }
    r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    return list(pages.values())


def clean_text(value):
    if isinstance(value, dict):
        value = value.get("value", "")
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def page_record(label, page):
    info = (page.get("imageinfo") or [{}])[0]
    title = page.get("title", "")
    mime = info.get("mime", "")
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    url = info.get("thumburl") or info.get("url", "")
    meta = info.get("extmetadata", {}) or {}
    desc = clean_text(meta.get("ImageDescription"))
    artist = clean_text(meta.get("Artist"))
    license_short = clean_text(meta.get("LicenseShortName"))
    license_url = clean_text(meta.get("LicenseUrl"))
    page_url = "https://commons.wikimedia.org/wiki/" + quote(title.replace(" ", "_"))
    haystack = " ".join([title, desc, artist, license_short])
    if mime not in {"image/jpeg", "image/png"}:
        return None
    if width < 640 or height < 480:
        return None
    if BAD_WORDS.search(haystack):
        return None
    if not url:
        return None
    return {
        "source_label": label,
        "title": title,
        "source_page": page_url,
        "image_url": url,
        "mime": mime,
        "width": width,
        "height": height,
        "description": desc,
        "artist": artist,
        "license": license_short,
        "license_url": license_url,
        "source": "Wikimedia Commons API",
        "real_photo_reason": "Commons photo file with traceable source URL; AI/render/illustration keywords filtered",
    }


def download_image(url, dest):
    with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60, stream=True) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".download")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)


def resize_to_jpeg(src, dest):
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = min(1.0, MAX_SIDE / max(w, h))
        if scale < 1.0:
            im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        im.save(dest, quality=92, optimize=True)
        return {"width": im.size[0], "height": im.size[1]}


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    GPT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = TARGET_DIR / "raw_downloads"
    raw_dir.mkdir(exist_ok=True)

    existing_hashes = set()
    records = []
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records.append(rec)
                if rec.get("sha256"):
                    existing_hashes.add(rec["sha256"])
    start_idx = len(records) + 1

    seen_urls = {r.get("image_url") for r in records}
    candidates = []
    for label, query in QUERIES:
        try:
            for page in commons_search(query, limit=60):
                rec = page_record(label, page)
                if rec and rec["image_url"] not in seen_urls:
                    candidates.append(rec)
                    seen_urls.add(rec["image_url"])
        except Exception as e:
            print(f"query failed: {query}: {type(e).__name__}: {e}", flush=True)
        time.sleep(0.5)

    accepted = 0
    for rec in candidates:
        if len(records) >= TARGET_COUNT:
            break
        image_id = f"real_{len(records) + 1:04d}"
        ext = ".jpg" if rec["mime"] == "image/jpeg" else ".png"
        raw = raw_dir / f"{image_id}{ext}"
        out = TARGET_DIR / f"{image_id}.jpg"
        gpt_copy = GPT_DIR / f"{image_id}.jpg"
        try:
            download_image(rec["image_url"], raw)
            digest = hashlib.sha256(raw.read_bytes()).hexdigest()
            if digest in existing_hashes:
                raw.unlink(missing_ok=True)
                continue
            size = resize_to_jpeg(raw, out)
            shutil.copy2(out, gpt_copy)
            rec.update({
                "image_id": image_id,
                "image": f"{image_id}.jpg",
                "local_resized_path": str(out),
                "workflow_image_path": str(gpt_copy),
                "resized_size": size,
                "sha256": digest,
            })
            records.append(rec)
            existing_hashes.add(digest)
            accepted += 1
            with MANIFEST.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"accepted {len(records)}/{TARGET_COUNT} {image_id} {rec['source_label']} {rec['title'][:80]}", flush=True)
            time.sleep(1.2)
        except Exception as e:
            print(f"skip {rec.get('title')}: {type(e).__name__}: {e}", flush=True)
            continue

    summary = {
        "target_count": TARGET_COUNT,
        "total_records": len(records),
        "accepted_this_run": accepted,
        "target_dir": str(TARGET_DIR),
        "workflow_gpt_dir": str(GPT_DIR),
        "manifest": str(MANIFEST),
        "complete": len(records) >= TARGET_COUNT,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if len(records) < TARGET_COUNT:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
