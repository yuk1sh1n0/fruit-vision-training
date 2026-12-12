#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单图 LocateAnything-3B 识别 -> 画 bbox -> 输出到桌面。
用法: python run_single_locate.py <图片路径> [类别1,类别2,...]
"""
import os, sys, re, json, time, shutil
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

MODEL_DIR = Path(r"D:\date\models\LocateAnything-3B")
OUT_ROOT = Path(r"D:\date\contemporary file\locateanything_pro_workflow\single_runs")
DESKTOP = Path(os.path.join(os.path.expanduser("~"), "Desktop"))
MAX_SIDE = 1280

COLORS = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
          "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9A6324"]

PROFILE = {"min_area": 25.0, "min_side": 2.0, "max_aspect": 6.0, "nms_iou": 0.40, "max_per_cat": 200,
           "max_new_tokens": 1536}

os.environ["LA_FLASH_MODEL"] = str(MODEL_DIR).replace("\\", "/")
os.environ["LA_FLASH_ATTN"] = "sdpa"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(MODEL_DIR))
os.chdir(str(MODEL_DIR))


def load_font(size=20):
    for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


FONT = load_font()


def norm_cat(cat):
    cat = cat.strip().lower()
    for needle, canon in [("apple", "apple"), ("dog", "dog"), ("puppy", "dog"), ("orange", "orange"),
                          ("pear", "pear"), ("grape", "grape"), ("banana", "banana"), ("tomato", "tomato")]:
        if needle in cat:
            return canon
    return cat


def iou(a, b):
    x1 = max(a['x1'], b['x1']); y1 = max(a['y1'], b['y1'])
    x2 = min(a['x2'], b['x2']); y2 = min(a['y2'], b['y2'])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a['area'] + b['area'] - inter
    return inter / union if union > 0 else 0.0


def parse_raw(raw, ow, oh, prof):
    candidates = []
    for cat, block in re.findall(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)", raw, flags=re.DOTALL):
        cat = norm_cat(cat)
        if cat in {"fruit", "object", "vegetable", "animal"}:
            continue
        for inner in re.findall(r"<box>(.*?)</box>", block, flags=re.DOTALL):
            if "none" in inner.lower():
                continue
            coords = [int(x) for x in re.findall(r"<(\d+)>", inner)]
            if len(coords) != 4:
                continue
            x1 = coords[0] / 999.0 * ow; y1 = coords[1] / 999.0 * oh
            x2 = coords[2] / 999.0 * ow; y2 = coords[3] / 999.0 * oh
            x1, x2 = sorted([max(0.0, min(float(ow), x1)), max(0.0, min(float(ow), x2))])
            y1, y2 = sorted([max(0.0, min(float(oh), y1)), max(0.0, min(float(oh), y2))])
            w = x2 - x1; h = y2 - y1; area = w * h
            if w < prof['min_side'] or h < prof['min_side'] or area < prof['min_area']:
                continue
            aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
            if aspect > prof['max_aspect']:
                continue
            candidates.append({"category": cat, "box": {"x1": round(x1, 1), "y1": round(y1, 1),
                                                        "x2": round(x2, 1), "y2": round(y2, 1),
                                                        "width": round(w, 1), "height": round(h, 1),
                                                        "area": round(area, 1)}})
    return candidates


def merge_detections(items, prof):
    kept = []
    for cat in sorted({d['category'] for d in items}):
        boxes = [d for d in items if d['category'] == cat]
        boxes.sort(key=lambda d: d['box']['area'], reverse=True)
        chosen = []
        for d in boxes:
            if all(iou(d['box'], old['box']) <= prof['nms_iou'] for old in chosen):
                chosen.append(d)
            if len(chosen) >= prof['max_per_cat']:
                break
        chosen.sort(key=lambda d: (d['box']['y1'], d['box']['x1']))
        kept.extend(chosen)
    kept.sort(key=lambda d: (d['category'], d['box']['y1'], d['box']['x1']))
    for i, d in enumerate(kept, 1):
        d['rank'] = i
    return kept


def draw(img, dets):
    dr = ImageDraw.Draw(img)
    cat_color = {}
    for d in dets:
        cat = d['category']
        cat_color.setdefault(cat, COLORS[len(cat_color) % len(COLORS)])
        color = cat_color[cat]
        b = d['box']
        x1, y1, x2, y2 = map(int, [b['x1'], b['y1'], b['x2'], b['y2']])
        for off in range(2):
            dr.rectangle([x1 - off, y1 - off, x2 + off, y2 + off], outline=color)
        label = f"{cat}"
        ty = max(0, y1 - 22)
        try:
            tb = dr.textbbox((x1 + 2, ty), label, font=FONT)
        except Exception:
            tb = (x1, ty, x1 + len(label) * 10, ty + 20)
        dr.rectangle(tb, fill=color)
        dr.text((x1 + 2, ty), label, fill="white", font=FONT)
    return img


def main():
    src = Path(sys.argv[1])
    cats = sys.argv[2].split(",") if len(sys.argv) > 2 else ["apple", "dog"]
    import torch
    from batch_utils import load, load_pil, generate_batch_hybrid

    img = Image.open(src).convert("RGB")
    ow, oh = img.size
    scale = min(1.0, MAX_SIDE / max(ow, oh))
    infer_img = img
    if scale < 0.999:
        infer_img = img.resize((int(round(ow * scale)), int(round(oh * scale))), Image.Resampling.LANCZOS)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + "_" + src.stem
    run_dir = OUT_ROOT / stem
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "infer.jpg"
    infer_img.save(tmp, quality=95)

    t0 = time.time()
    load()
    print(f"model loaded {time.time()-t0:.1f}s VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    prompt = "Locate all the instances that matches the following description: " + "</c>".join(cats) + "."
    t1 = time.time()
    raw = generate_batch_hybrid([(load_pil(str(tmp)), prompt)], temperature=0.0,
                                max_new_tokens=PROFILE['max_new_tokens'], scheduler='eager')[0]
    print("infer %.1fs" % (time.time() - t1), flush=True)
    print("RAW:", raw[:600], flush=True)

    dets = merge_detections(parse_raw(raw, ow, oh, PROFILE), PROFILE)
    cats_count = defaultdict(int)
    for d in dets:
        cats_count[d['category']] += 1
    print("DETECTIONS:", len(dets), dict(cats_count), flush=True)

    annotated = draw(img.copy(), dets)
    out_name = f"locate_{src.stem}.jpg"
    out_path = DESKTOP / out_name
    annotated.save(out_path, quality=95)

    (run_dir / "result.json").write_text(json.dumps({
        "image": str(src), "image_size": {"width": ow, "height": oh}, "prompt": prompt,
        "num_detections": len(dets), "category_counts": dict(cats_count),
        "detections": dets, "raw_response": raw
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(out_path, run_dir / out_name)
    print("SAVED:", out_path, flush=True)


if __name__ == "__main__":
    main()
