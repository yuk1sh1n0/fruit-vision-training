#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用项目原有 run_single_locate.py 的绘制函数（字体/颜色/描边完全一致）输出两张独立结果图。

不拼图、不加标题、不加任何额外标注 —— 就是原脚本会输出的那种结果图。

用法: python render_prompts_real_0013.py <图片路径> [泛化类别] [具体类别]
输出: 桌面 locate_<stem>_<类别>.jpg  ×2
"""
import os, sys, json, time
from pathlib import Path

SCRIPTS = Path(r"D:\date\contemporary file\locateanything_pro_workflow\scripts")
sys.path.insert(0, str(SCRIPTS))

# 导入原脚本：会执行其模块级设置（chdir 到模型目录、设置环境变量、加载字体）
import run_single_locate as R

from PIL import Image

STAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_DIR = R.OUT_ROOT / (STAMP + "_render_prompts_real_0013")


def parse_keep_generic(raw, ow, oh, prof):
    """与 R.parse_raw 完全一致，只是不丢弃 fruit/object 这类泛化类别。"""
    import re
    cands = []
    for cat, block in re.findall(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)", raw, flags=re.DOTALL):
        cat = R.norm_cat(cat)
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
            cands.append({"category": cat, "box": {"x1": round(x1, 1), "y1": round(y1, 1),
                                                   "x2": round(x2, 1), "y2": round(y2, 1),
                                                   "width": round(w, 1), "height": round(h, 1),
                                                   "area": round(area, 1)}})
    return cands


def main():
    src = Path(sys.argv[1])
    gen_cat = sys.argv[2] if len(sys.argv) > 2 else "fruit"
    spec_cat = sys.argv[3] if len(sys.argv) > 3 else "orange"

    img = Image.open(src).convert("RGB")
    ow, oh = img.size
    scale = min(1.0, R.MAX_SIDE / max(ow, oh))
    infer_img = img if scale >= 0.999 else img.resize(
        (int(round(ow * scale)), int(round(oh * scale))), Image.Resampling.LANCZOS)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RUN_DIR / "infer.jpg"
    infer_img.save(tmp, quality=95)

    import torch
    from batch_utils import load, load_pil, generate_batch_hybrid
    t0 = time.time()
    load()
    print("model loaded %.1fs VRAM=%.2fGB" % (time.time() - t0, torch.cuda.memory_allocated() / 1e9), flush=True)

    summary = {}
    jobs = [("generic", [gen_cat], True), ("specific", [spec_cat], False)]
    for tag, cats, keep_generic in jobs:
        prompt = ("Locate all the instances that matches the following description: "
                  + "</c>".join(cats) + ".")
        t1 = time.time()
        raw = generate_batch_hybrid([(load_pil(str(tmp)), prompt)], temperature=0.0,
                                    max_new_tokens=R.PROFILE['max_new_tokens'], scheduler='eager')[0]
        dets_raw = parse_keep_generic(raw, ow, oh, R.PROFILE) if keep_generic \
            else R.parse_raw(raw, ow, oh, R.PROFILE)
        dets = R.merge_detections(dets_raw, R.PROFILE)

        # 关键：用原脚本的 draw()，字体 FONT、颜色 COLORS、描边方式与历史结果完全一致
        annotated = R.draw(img.copy(), dets)
        out = R.DESKTOP / ("locate_%s_%s.jpg" % (src.stem, cats[0]))
        annotated.save(out, quality=95)

        cc = {}
        for d in dets:
            cc[d["category"]] = cc.get(d["category"], 0) + 1
        summary[tag] = {"prompt": prompt, "num_detections": len(dets), "category_counts": cc,
                        "infer_seconds": round(time.time() - t1, 1), "output": str(out),
                        "raw_response": raw, "detections": dets}
        print("  %s -> %d dets %s  saved %s" % (tag, len(dets), cc, out), flush=True)

    (RUN_DIR / "result.json").write_text(
        json.dumps({"image": str(src), "image_size": {"width": ow, "height": oh},
                    "model": "LocateAnything-3B", "temperature": 0.0, **summary},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("JSON:", RUN_DIR / "result.json", flush=True)


if __name__ == "__main__":
    main()
