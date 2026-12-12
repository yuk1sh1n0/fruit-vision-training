#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实调用 LocateAnything-3B，对比两种 prompt 在同一张图上的输出。

用法: python compare_prompts_real_0013.py <图片路径> [泛化类别] [具体类别]

对比 A: "fruit"            （宽泛 prompt，允许输出泛化类别）
对比 B: "orange"           （image-specific category query）
两次推理都在同一进程内完成，模型只加载一次；temperature=0 保证确定性。
所有结果（检测框、类别计数、原始响应、耗时）写入 single_runs/<时间戳>_compare_prompts/
"""
import os, sys, re, json, time
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

MODEL_DIR = Path(r"D:\date\models\LocateAnything-3B")
OUT_ROOT = Path(r"D:\date\contemporary file\locateanything_pro_workflow\single_runs")
DESKTOP = Path(os.path.join(os.path.expanduser("~"), "Desktop"))
MAX_SIDE = 1280

os.environ["LA_FLASH_MODEL"] = str(MODEL_DIR).replace("\\", "/")
os.environ["LA_FLASH_ATTN"] = "sdpa"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(MODEL_DIR))
os.chdir(str(MODEL_DIR))

PROFILE = {"min_area": 25.0, "min_side": 2.0, "max_aspect": 6.0,
           "nms_iou": 0.40, "max_per_cat": 200, "max_new_tokens": 1536}

FONT_PATH = r"C:\Windows\Fonts\arialbd.ttf"
FONT_PATH_R = r"C:\Windows\Fonts\arial.ttf"


def norm_cat(cat):
    cat = cat.strip().lower()
    for needle, canon in [("apple", "apple"), ("orange", "orange"), ("pear", "pear"),
                          ("grape", "grape"), ("banana", "banana"), ("tomato", "tomato"),
                          ("lemon", "lemon"), ("peach", "peach"), ("mango", "mango"),
                          ("fruit", "fruit")]:
        if needle in cat:
            return canon
    return cat


def iou(a, b):
    x1 = max(a['x1'], b['x1']); y1 = max(a['y1'], b['y1'])
    x2 = min(a['x2'], b['x2']); y2 = min(a['y2'], b['y2'])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a['area'] + b['area'] - inter
    return inter / union if union > 0 else 0.0


def parse_raw(raw, ow, oh, prof, allow_generic=False):
    cands = []
    for cat, block in re.findall(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)", raw, flags=re.DOTALL):
        cat = norm_cat(cat)
        if not allow_generic and cat in {"fruit", "object", "vegetable", "animal"}:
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
            w, h = x2 - x1, y2 - y1
            area = w * h
            if w < prof['min_side'] or h < prof['min_side'] or area < prof['min_area']:
                continue
            if max(w / max(h, 1e-6), h / max(w, 1e-6)) > prof['max_aspect']:
                continue
            cands.append({"category": cat,
                          "box": {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                                  "width": round(w, 1), "height": round(h, 1), "area": round(area, 1)}})
    return cands


def merge(dets, prof):
    kept = []
    for cat in sorted({d['category'] for d in dets}):
        boxes = [d for d in dets if d['category'] == cat]
        boxes.sort(key=lambda d: d['box']['area'], reverse=True)
        chosen = []
        for d in boxes:
            if all(iou(d['box'], o['box']) <= prof['nms_iou'] for o in chosen):
                chosen.append(d)
            if len(chosen) >= prof['max_per_cat']:
                break
        chosen.sort(key=lambda d: (d['box']['y1'], d['box']['x1']))
        kept.extend(chosen)
    return kept


def run_one(generate_batch_hybrid, load_pil, img_path, cats, allow_generic):
    prompt = ("Locate all the instances that matches the following description: "
              + "</c>".join(cats) + ".")
    t1 = time.time()
    raw = generate_batch_hybrid([(load_pil(str(img_path)), prompt)], temperature=0.0,
                                max_new_tokens=PROFILE['max_new_tokens'], scheduler='eager')[0]
    infer_s = time.time() - t1
    dets = merge(parse_raw(raw, *IMG_SIZE, PROFILE, allow_generic=allow_generic), PROFILE)
    cc = defaultdict(int)
    for d in dets:
        cc[d['category']] += 1
    return {"prompt": prompt, "raw_response": raw, "infer_seconds": round(infer_s, 1),
            "num_detections": len(dets), "category_counts": dict(cc), "detections": dets}


def main():
    src = Path(sys.argv[1])
    generic_cat = sys.argv[2] if len(sys.argv) > 2 else "fruit"
    specific_cat = sys.argv[3] if len(sys.argv) > 3 else "orange"

    global IMG_SIZE
    img = Image.open(src).convert("RGB")
    ow, oh = img.size
    IMG_SIZE = (ow, oh)
    scale = min(1.0, MAX_SIDE / max(ow, oh))
    infer_img = img if scale >= 0.999 else img.resize(
        (int(round(ow * scale)), int(round(oh * scale))), Image.Resampling.LANCZOS)

    run_dir = OUT_ROOT / (time.strftime("%Y%m%d_%H%M%S") + "_compare_real_0013")
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "infer.jpg"
    infer_img.save(tmp, quality=95)

    import torch
    from batch_utils import load, load_pil, generate_batch_hybrid
    t0 = time.time()
    load()
    print("model loaded %.1fs VRAM=%.2fGB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9), flush=True)

    a = run_one(generate_batch_hybrid, load_pil, tmp, [generic_cat], allow_generic=True)
    print("A done:", a["num_detections"], a["category_counts"], flush=True)
    b = run_one(generate_batch_hybrid, load_pil, tmp, [specific_cat], allow_generic=False)
    print("B done:", b["num_detections"], b["category_counts"], flush=True)

    payload = {
        "image": str(src), "image_size": {"width": ow, "height": oh},
        "model": "LocateAnything-3B", "temperature": 0.0, "scheduler": "eager",
        "A_broad_prompt": a, "B_specific_prompt": b,
    }
    (run_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED JSON:", run_dir / "result.json", flush=True)
    print("COUNTS_A:", a["category_counts"], "COUNTS_B:", b["category_counts"], flush=True)


IMG_SIZE = (800, 800)

if __name__ == "__main__":
    main()
