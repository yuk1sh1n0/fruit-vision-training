#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, re, csv, json, time, gc
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

BASE = Path(r"D:/date/contemporary file/blender_spatial_fruit_workflow")
TRIAL = Path(os.environ.get("TRIAL_DIR", str(BASE / "datasets/fruit_search_v3_rotating_camera/gui_render_trial")))
IMG_DIR = Path(os.environ.get("IMG_DIR", str(TRIAL / "rgb")))
if not IMG_DIR.exists():
    IMG_DIR = TRIAL
OUT_DIR = Path(os.environ.get("LOCATE_OUT_DIR", str(TRIAL if os.environ.get("LOCATE_FLAT_OUTPUT") == "1" else TRIAL / "locate_results")))
MODEL_DIR = Path(r"D:/date/models/LocateAnything-3B")
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUERY = os.environ.get("LOCATE_QUERY", "blueberry</c>fruit")
MAX_SIDE = 1280
COLORS = ["#e6194B","#3cb44b","#4363d8","#f58231","#911eb4","#46f0f0"]

os.environ["LA_FLASH_MODEL"] = str(MODEL_DIR).replace("\\", "/")
os.environ["LA_FLASH_ATTN"] = "sdpa"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(MODEL_DIR))
os.chdir(str(MODEL_DIR))

def load_font(size=18):
    for fp in [r"C:/Windows/Fonts/simhei.ttf", r"C:/Windows/Fonts/msyh.ttc", r"C:/Windows/Fonts/arial.ttf"]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()
FONT = load_font()

def resize_for_infer(img_path):
    img = Image.open(img_path).convert("RGB")
    w,h = img.size
    scale = min(1.0, MAX_SIDE / max(w,h))
    if scale >= 0.999:
        return img_path, w, h, 1.0
    tmp_dir = OUT_DIR / "_tmp_resized"
    tmp_dir.mkdir(exist_ok=True)
    tmp = tmp_dir / f"{img_path.stem}_max{MAX_SIDE}.jpg"
    img.resize((int(w*scale), int(h*scale)), Image.Resampling.LANCZOS).save(tmp, quality=94)
    return tmp, w, h, scale

def norm_cat(cat):
    cat = cat.strip().lower()
    if "blueberr" in cat or "berry" in cat:
        return "blueberry"
    if "fruit" in cat:
        return "fruit"
    return cat

def iou(a,b):
    x1=max(a['x1'],b['x1']); y1=max(a['y1'],b['y1']); x2=min(a['x2'],b['x2']); y2=min(a['y2'],b['y2'])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=a['area']+b['area']-inter
    return inter/union if union>0 else 0

def parse_raw(raw, ow, oh):
    dets=[]; raw_counts=defaultdict(int); none_counts=defaultdict(int)
    for cat, block in re.findall(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)", raw, flags=re.DOTALL):
        cat=norm_cat(cat)
        for inner in re.findall(r"<box>(.*?)</box>", block, flags=re.DOTALL):
            raw_counts[cat]+=1
            if "none" in inner.lower():
                none_counts[cat]+=1; continue
            coords=[int(x) for x in re.findall(r"<(\d+)>", inner)]
            if len(coords)!=4: continue
            x1=coords[0]/999*ow; y1=coords[1]/999*oh; x2=coords[2]/999*ow; y2=coords[3]/999*oh
            x1,x2=sorted([max(0,min(ow,x1)), max(0,min(ow,x2))]); y1,y2=sorted([max(0,min(oh,y1)), max(0,min(oh,y2))])
            w=x2-x1; h=y2-y1; area=w*h
            if w < 4 or h < 4 or area < 40: continue
            dets.append({"category":cat,"box":{"x1":round(x1,1),"y1":round(y1,1),"x2":round(x2,1),"y2":round(y2,1),"width":round(w,1),"height":round(h,1),"area":round(area,1)}})
    return dets, dict(raw_counts), dict(none_counts)

def merge(dets):
    # prefer blueberry over generic fruit when overlapping
    dets=sorted(dets, key=lambda d: (d['category']!='blueberry', -d['box']['area']))
    kept=[]
    for d in dets:
        if all(iou(d['box'], k['box']) <= 0.45 for k in kept):
            kept.append(d)
    kept.sort(key=lambda d:(d['box']['y1'], d['box']['x1']))
    for i,d in enumerate(kept,1): d['rank']=i
    return kept

def draw_annotated(img_path, dets, out_path):
    img=Image.open(img_path).convert('RGB')
    dr=ImageDraw.Draw(img)
    for d in dets:
        color=COLORS[(d['rank']-1)%len(COLORS)]
        b=d['box']; x1,y1,x2,y2=map(int,[b['x1'],b['y1'],b['x2'],b['y2']])
        for off in range(3): dr.rectangle([x1-off,y1-off,x2+off,y2+off], outline=color)
        label=f"#{d['rank']} {d['category']}"
        ty=max(0,y1-22)
        tb=dr.textbbox((x1,ty), label, font=FONT)
        dr.rectangle(tb, fill=color); dr.text((x1,ty), label, fill='white', font=FONT)
    img.save(out_path, quality=95)


def main():
    import torch
    from batch_utils import load, load_pil, generate_batch_hybrid
    img_glob = os.environ.get('IMG_GLOB', '*.png')
    images = sorted(IMG_DIR.glob(img_glob))
    if os.environ.get('SKIP_EXISTING', '0') == '1':
        images = [p for p in images if not (OUT_DIR / f'{p.stem}.locate.json').exists()]
    limit = int(os.environ.get('LOCATE_LIMIT', '0') or '0')
    if limit > 0:
        images = images[:limit]
    print('images', len(images), 'glob', img_glob, 'out', OUT_DIR, flush=True)
    t0=time.time(); load(); print(f'model_loaded {time.time()-t0:.1f}s VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)
    summary=[]
    for p in images:
        infer, ow, oh, scale = resize_for_infer(p)
        t=time.time()
        raw = generate_batch_hybrid([(load_pil(str(infer)), QUERY)], temperature=0.0, max_new_tokens=1024, scheduler='eager')[0]
        dets, raw_counts, none_counts = parse_raw(raw, ow, oh)
        final = merge(dets)
        cats=defaultdict(int)
        for d in final: cats[d['category']]+=1
        result={"image":p.name,"image_path":str(p).replace('\\','/'),"image_size":{"width":ow,"height":oh},"model":"LocateAnything-3B","query":QUERY,"num_detections":len(final),"category_counts":dict(cats),"detections":final,"raw_box_counts":raw_counts,"none_box_counts":none_counts,"raw_response":raw,"elapsed_sec":round(time.time()-t,1)}
        (OUT_DIR/f'{p.stem}.locate.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        with open(OUT_DIR/f'{p.stem}.locate.csv','w',newline='',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f, fieldnames=['image','rank','category','x1','y1','x2','y2','width','height','area'])
            wr.writeheader()
            for d in final:
                wr.writerow({'image':p.name,'rank':d['rank'],'category':d['category'],**d['box']})
        draw_annotated(p, final, OUT_DIR/f'{p.stem}_annotated.jpg')
        print(p.name, '->', len(final), dict(cats), result['elapsed_sec'], 's', flush=True)
        summary.append({k:result[k] for k in ['image','num_detections','category_counts','elapsed_sec']})
        gc.collect(); torch.cuda.empty_cache()
    (OUT_DIR/'summary.json').write_text(json.dumps({'count':len(summary),'results':summary}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DONE', OUT_DIR, flush=True)

if __name__ == '__main__':
    main()
