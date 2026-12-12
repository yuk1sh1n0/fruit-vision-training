#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect real fruit/orchard photos via Bing image search.

Fallback when Wikimedia upload is rate-limited. Saves a traceable manifest with
search page, source image URL, page URL when available, sha256, and local paths.
AI/render/illustration keywords are filtered from URLs/titles/snippets.
"""
import html
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from urllib.parse import quote_plus, unquote

import requests
from PIL import Image, ImageOps

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
TARGET_DIR = WORKFLOW_DIR / "hard_cases" / "_vision_resized" / "real_photo_100"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
MANIFEST = TARGET_DIR / "real_photo_sources.jsonl"
SUMMARY = TARGET_DIR / "bing_download_report.json"
RAW_DIR = TARGET_DIR / "raw_downloads_bing"
MAX_SIDE = 1280
TARGET_COUNT = 100
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36"

QUERIES = [
    ("apple", "apple orchard apples on tree real photo"),
    ("apple", "red apples on tree real photograph"),
    ("orange", "orange tree oranges real photo orchard"),
    ("orange", "citrus orchard fruit real photograph"),
    ("pear", "pear tree pears real photo orchard"),
    ("peach", "peach orchard peaches real photo"),
    ("grape", "grapes on vine vineyard real photo"),
    ("blueberry", "blueberries on bush real photo"),
    ("strawberry", "strawberries on plant field real photo"),
    ("tomato", "tomatoes on plant real photo"),
    ("banana", "banana bunch on tree plantation real photo"),
    ("fruit", "mixed fruit orchard real photo"),
]
BAD = re.compile(r"(ai.generated|ai-generated|midjourney|stable.?diffusion|dall.?e|prompt|render|cgi|3d|illustration|drawing|painting|vector|clipart|cartoon|logo|wallpaper)", re.I)
GOOD_EXT = re.compile(r"\.(jpg|jpeg|png)(\?|$)", re.I)


def load_existing():
    records, hashes, urls = [], set(), set()
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            if rec.get("sha256"):
                hashes.add(rec["sha256"])
            if rec.get("image_url"):
                urls.add(rec["image_url"])
    return records, hashes, urls


def bing_search(label, query, first=0):
    url = f"https://www.bing.com/images/search?q={quote_plus(query)}&first={first}&qft=+filterui:photo-photo"
    r = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8,zh-CN;q=0.6"}, timeout=30)
    r.raise_for_status()
    text = r.text
    items = []
    # Bing embeds JSON-ish metadata in m attributes.
    for m in re.finditer(r"m=\"(\{.*?\})\"", text):
        raw = html.unescape(m.group(1))
        try:
            data = json.loads(raw)
        except Exception:
            continue
        img_url = data.get("murl") or data.get("turl")
        page_url = data.get("purl") or data.get("surl")
        title = html.unescape(data.get("t", ""))
        if img_url:
            items.append({"source_label": label, "query": query, "search_url": url, "image_url": img_url, "source_page": page_url, "title": title})
    # Fallback regex for escaped murl.
    for m in re.finditer(r'"murl":"(.*?)"', text):
        img_url = m.group(1).encode('utf-8').decode('unicode_escape')
        items.append({"source_label": label, "query": query, "search_url": url, "image_url": img_url, "source_page": "", "title": ""})
    return items


def likely_real_photo(item):
    hay = " ".join(str(item.get(k, "")) for k in ["image_url", "source_page", "title", "query"])
    if BAD.search(hay):
        return False
    if not item.get("image_url", "").startswith(("http://", "https://")):
        return False
    return True


def download(url, dest):
    with requests.get(url, headers={"User-Agent": USER_AGENT, "Referer": "https://www.bing.com/"}, timeout=30, stream=True) as r:
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "").lower()
        if "image" not in ctype and not GOOD_EXT.search(url):
            raise ValueError(f"not image content-type={ctype}")
        tmp = dest.with_suffix(".download")
        size = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1024 * 128):
                if chunk:
                    size += len(chunk)
                    if size > 15 * 1024 * 1024:
                        raise ValueError("too large")
                    f.write(chunk)
        if size < 20 * 1024:
            raise ValueError("too small")
        tmp.replace(dest)


def resize(src, dest):
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if w < 400 or h < 300:
            raise ValueError(f"too small dimensions {w}x{h}")
        scale = min(1.0, MAX_SIDE / max(w, h))
        if scale < 1:
            im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        im.save(dest, quality=92, optimize=True)
        return {"width": im.size[0], "height": im.size[1], "original_width": w, "original_height": h}


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    GPT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)
    records, hashes, urls = load_existing()
    accepted_this_run = 0
    candidates = []
    for label, query in QUERIES:
        for first in [0, 35, 70, 105, 140]:
            try:
                candidates.extend(bing_search(label, query, first=first))
                time.sleep(0.8)
            except Exception as e:
                print(f"search failed {query} first={first}: {type(e).__name__}: {e}", flush=True)
    print(f"candidates={len(candidates)} existing={len(records)}", flush=True)

    for item in candidates:
        if len(records) >= TARGET_COUNT:
            break
        if item["image_url"] in urls or not likely_real_photo(item):
            continue
        image_id = f"real_{len(records)+1:04d}"
        raw = RAW_DIR / f"{image_id}.img"
        out = TARGET_DIR / f"{image_id}.jpg"
        gpt_img = GPT_DIR / f"{image_id}.jpg"
        try:
            download(item["image_url"], raw)
            digest = hashlib.sha256(raw.read_bytes()).hexdigest()
            if digest in hashes:
                continue
            size = resize(raw, out)
            shutil.copy2(out, gpt_img)
            rec = {
                **item,
                "image_id": image_id,
                "image": f"{image_id}.jpg",
                "local_resized_path": str(out),
                "workflow_image_path": str(gpt_img),
                "resized_size": size,
                "sha256": digest,
                "source": "Bing image search result; filtered for real-photo query and non-AI keywords",
                "real_photo_reason": "Query asks for real photo/photograph; Bing photo filter used; AI/render/illustration keywords filtered; source URL retained for audit",
            }
            with MANIFEST.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records.append(rec); hashes.add(digest); urls.add(item["image_url"])
            accepted_this_run += 1
            print(f"accepted {len(records)}/{TARGET_COUNT} {image_id} {item['source_label']} {item.get('title','')[:60]}", flush=True)
            time.sleep(0.25)
        except Exception as e:
            print(f"skip {image_id}: {type(e).__name__}: {e}", flush=True)
            continue

    summary = {"target_count": TARGET_COUNT, "total_records": len(records), "accepted_this_run": accepted_this_run, "complete": len(records) >= TARGET_COUNT, "manifest": str(MANIFEST), "target_dir": str(TARGET_DIR)}
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if len(records) < TARGET_COUNT:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
