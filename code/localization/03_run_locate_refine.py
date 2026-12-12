#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据 hard_cases/gpt_labeled/*.gpt.json 调用本地 LocateAnything-3B 二次定位。
输出 hard_cases/locate_refined/*.locate.json / .csv / *_annotated.jpg。
"""
import os, sys, re, csv, json, time, gc
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
OUT_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
TMP_DIR = OUT_DIR / "_tmp_resized"
MODEL_DIR = Path(r"D:\date\models\LocateAnything-3B")
MAX_SIDE = int(os.environ.get("LA_WORKFLOW_MAX_SIDE", "1280"))
ONLY_IDS = {x.strip() for x in os.environ.get("LA_WORKFLOW_ONLY_IDS", "").split(",") if x.strip()}
MAX_QUERIES_PER_IMAGE = int(os.environ.get("LA_WORKFLOW_MAX_QUERIES_PER_IMAGE", "3"))
MAX_NEW_TOKENS_LIMIT = int(os.environ.get("LA_WORKFLOW_MAX_NEW_TOKENS", "0"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

PROFILE = {
    "normal": {"min_area": 80.0, "min_side": 3.0, "max_aspect": 5.0, "nms_iou": 0.45, "max_per_cat": 120, "max_new_tokens": 1024},
    "dense_single": {"min_area": 25.0, "min_side": 2.0, "max_aspect": 4.5, "nms_iou": 0.35, "max_per_cat": 220, "max_new_tokens": 1536},
    "negative": {"min_area": 80.0, "min_side": 3.0, "max_aspect": 5.0, "nms_iou": 0.45, "max_per_cat": 20, "max_new_tokens": 512},
}
DENSE_LABELS = {"blueberry", "grape", "apple", "pear", "orange", "tomato"}
COLORS = ["#e6194B","#3cb44b","#4363d8","#f58231","#911eb4","#46f0f0","#f032e6","#bcf60c","#fabebe","#008080","#e6beff","#9A6324"]

os.environ["LA_FLASH_MODEL"] = str(MODEL_DIR).replace("\\", "/")
os.environ["LA_FLASH_ATTN"] = "sdpa"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(MODEL_DIR))
os.chdir(str(MODEL_DIR))

def load_font(size=18):
    for fp in [r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()
FONT = load_font()

def resize_for_infer(img_path):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    scale = min(1.0, MAX_SIDE / max(w, h))
    if scale >= 0.999:
        return img_path, w, h, 1.0
    nw, nh = int(round(w * scale)), int(round(h * scale))
    tmp = TMP_DIR / f"{img_path.stem}_max{MAX_SIDE}.jpg"
    img.resize((nw, nh), Image.Resampling.LANCZOS).save(tmp, quality=94)
    return tmp, w, h, scale

def iou(a, b):
    x1=max(a['x1'], b['x1']); y1=max(a['y1'], b['y1']); x2=min(a['x2'], b['x2']); y2=min(a['y2'], b['y2'])
    inter=max(0.0, x2-x1)*max(0.0, y2-y1)
    union=a['area']+b['area']-inter
    return inter/union if union > 0 else 0.0

def norm_cat(cat):
    cat=cat.strip().lower()
    cat=cat.replace(" cluster", "").replace(" tree", "").replace(" fruit", "")
    # LocateAnything often echoes natural-language queries as <ref> labels.
    # Collapse those phrases back to canonical labels before NMS/merge/export.
    phrase_aliases = [
        ("blueberr", "blueberry"),
        ("apple", "apple"),
        ("pear", "pear"),
        ("orange", "orange"),
        ("tomato", "tomato"),
        ("grape", "grape"),
        ("strawberr", "strawberry"),
        ("peach", "peach"),
        ("banana", "banana"),
    ]
    for needle, canonical in phrase_aliases:
        if needle in cat:
            return canonical
    aliases = {"berries":"blueberry", "berry":"blueberry"}
    return aliases.get(cat, cat)

def parse_raw(raw, ow, oh, prof):
    raw_counts=defaultdict(int); none_counts=defaultdict(int); candidates=[]
    for cat, block in re.findall(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)", raw, flags=re.DOTALL):
        cat=norm_cat(cat)
        if cat in {"fruit", "object", "vegetable"}:
            continue
        for inner in re.findall(r"<box>(.*?)</box>", block, flags=re.DOTALL):
            raw_counts[cat]+=1
            if "none" in inner.lower():
                none_counts[cat]+=1
                continue
            coords=[int(x) for x in re.findall(r"<(\d+)>", inner)]
            if len(coords) != 4:
                continue
            x1=coords[0]/999.0*ow; y1=coords[1]/999.0*oh; x2=coords[2]/999.0*ow; y2=coords[3]/999.0*oh
            x1,x2=sorted([max(0.0,min(float(ow),x1)), max(0.0,min(float(ow),x2))])
            y1,y2=sorted([max(0.0,min(float(oh),y1)), max(0.0,min(float(oh),y2))])
            w=x2-x1; h=y2-y1; area=w*h
            if w < prof['min_side'] or h < prof['min_side'] or area < prof['min_area']:
                continue
            aspect=max(w/max(h,1e-6), h/max(w,1e-6))
            if aspect > prof['max_aspect']:
                continue
            candidates.append({"category":cat, "box":{"x1":round(x1,1),"y1":round(y1,1),"x2":round(x2,1),"y2":round(y2,1),"width":round(w,1),"height":round(h,1),"area":round(area,1)}})
    return candidates, dict(raw_counts), dict(none_counts)

def merge_detections(items, prof):
    kept=[]
    for cat in sorted({d['category'] for d in items}):
        boxes=[d for d in items if d['category']==cat]
        boxes.sort(key=lambda d:d['box']['area'], reverse=True)
        chosen=[]
        for d in boxes:
            if all(iou(d['box'], old['box']) <= prof['nms_iou'] for old in chosen):
                chosen.append(d)
            if len(chosen) >= prof['max_per_cat']:
                break
        chosen.sort(key=lambda d:(d['box']['y1'], d['box']['x1']))
        kept.extend(chosen)
    kept.sort(key=lambda d:(d['category'], d['box']['y1'], d['box']['x1']))
    for i,d in enumerate(kept,1):
        d['rank']=i
    return kept

def draw(img, dets):
    dr=ImageDraw.Draw(img); cat_color={}
    for d in dets:
        cat=d['category']; cat_color.setdefault(cat, COLORS[len(cat_color)%len(COLORS)]); color=cat_color[cat]
        b=d['box']; x1,y1,x2,y2=map(int,[b['x1'],b['y1'],b['x2'],b['y2']])
        for off in range(2): dr.rectangle([x1-off,y1-off,x2+off,y2+off], outline=color)
        label=f"#{d['rank']} {cat}"; ty=max(0,y1-20)
        try: tb=dr.textbbox((x1,ty), label, font=FONT)
        except Exception: tb=(x1,ty,x1+len(label)*9,ty+18)
        dr.rectangle(tb, fill=color); dr.text((x1,ty), label, fill="white", font=FONT)
    return img

def pick_profile(gpt):
    if gpt.get('recommended_action') == 'reject_or_use_as_negative' or not gpt.get('objects'):
        return 'negative'
    labels = {o.get('canonical_label') for o in gpt.get('objects', [])}
    if labels & DENSE_LABELS:
        return 'dense_single'
    return 'normal'

def main():
    import torch
    from batch_utils import load, load_pil, generate_batch_hybrid
    print('='*70, flush=True)
    print('LocateAnything-Pro refine from GPT/Hermes labels', flush=True)
    print('workflow:', WORKFLOW_DIR, flush=True)
    t0=time.time(); load(); print(f'model loaded {time.time()-t0:.1f}s VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)
    summaries=[]
    for gp in sorted(GPT_DIR.glob('*.gpt.json')):
        gpt=json.loads(gp.read_text(encoding='utf-8'))
        image_id=gpt['image_id']
        if ONLY_IDS and image_id not in ONLY_IDS:
            continue
        out_json = OUT_DIR / f'{image_id}.locate.json'
        out_csv = OUT_DIR / f'{image_id}.locate.csv'
        out_img = OUT_DIR / f'{image_id}_refined_annotated.jpg'
        if out_json.exists() and out_csv.exists() and out_img.exists():
            try:
                previous=json.loads(out_json.read_text(encoding='utf-8'))
                summaries.append({'image':previous.get('image'), 'profile':previous.get('profile'), 'queries':previous.get('queries', []), 'detections':previous.get('num_detections',0), 'categories':previous.get('category_counts',{}), 'status':'skipped_existing', 'elapsed_sec':0})
                print(f"[{image_id}] skip existing -> {previous.get('num_detections',0)} boxes {previous.get('category_counts',{})}", flush=True)
                continue
            except Exception:
                pass
        img_path=GPT_DIR / gpt.get('image', f'{image_id}.jpg')
        if not img_path.exists():
            summaries.append({'image':gpt.get('image'), 'error':'image not found'})
            continue
        queries=gpt.get('locateanything_queries') or []
        profile_name=pick_profile(gpt)
        prof=dict(PROFILE[profile_name])
        if MAX_NEW_TOKENS_LIMIT > 0:
            prof['max_new_tokens'] = min(prof['max_new_tokens'], MAX_NEW_TOKENS_LIMIT)
        infer_path, ow, oh, scale = resize_for_infer(img_path)
        print(f'[{image_id}] profile={profile_name} queries={queries}', flush=True)
        raw_records=[]; combined=[]; raw_total=defaultdict(int); none_total=defaultdict(int)
        start=time.time()
        if not queries:
            result={
                'schema_version':'1.0','image_id':image_id,'image':img_path.name,'image_size':{'width':ow,'height':oh},
                'model':'LocateAnything-3B','stage':'gpt_refine','profile':profile_name,'queries':[],
                'resize_scale_for_inference':scale,'num_detections':0,'category_counts':{},
                'raw_box_counts':{},'none_box_counts':{},'detections':[], 'raw_records':[],
                'status':'negative_no_query','elapsed_sec':0
            }
        else:
            for q in queries[:MAX_QUERIES_PER_IMAGE]:
                raw=generate_batch_hybrid([(load_pil(str(infer_path)), q)], temperature=0.0, max_new_tokens=prof['max_new_tokens'], scheduler='eager')[0]
                dets, raw_counts, none_counts = parse_raw(raw, ow, oh, prof)
                for d in dets:
                    d['source_query']=q
                raw_records.append({'query':q,'detections':len(dets),'raw_counts':raw_counts,'none_counts':none_counts,'raw_response':raw})
                for k,v in raw_counts.items(): raw_total[k]+=v
                for k,v in none_counts.items(): none_total[k]+=v
                combined.extend(dets)
                # 密集/困难图允许多 query 合并；普通图首 query 有结果就停止
                if profile_name == 'normal' and dets:
                    break
            final=merge_detections(combined, prof)
            cats=defaultdict(int)
            for d in final: cats[d['category']]+=1
            result={
                'schema_version':'1.0','image_id':image_id,'image':img_path.name,'image_size':{'width':ow,'height':oh},
                'model':'LocateAnything-3B','stage':'gpt_refine','profile':profile_name,'queries':queries,
                'resize_scale_for_inference':scale,'num_detections':len(final),'category_counts':dict(cats),
                'raw_box_counts':dict(raw_total),'none_box_counts':dict(none_total),'detections':final,
                'raw_records':raw_records,'status':'done','elapsed_sec':round(time.time()-start,1)
            }
            draw(Image.open(img_path).convert('RGB'), final).save(OUT_DIR/f'{image_id}_refined_annotated.jpg', quality=95)
            with open(OUT_DIR/f'{image_id}.locate.csv','w',newline='',encoding='utf-8-sig') as f:
                wr=csv.DictWriter(f, fieldnames=['image','rank','category','x1','y1','x2','y2','width','height','area','source_query'])
                wr.writeheader()
                for d in final:
                    wr.writerow({'image':img_path.name,'rank':d['rank'],'category':d['category'],**d['box'],'source_query':d.get('source_query','')})
        (OUT_DIR/f'{image_id}.locate.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        summaries.append({'image':img_path.name,'profile':profile_name,'queries':queries,'detections':result['num_detections'],'categories':result['category_counts'],'status':result['status'],'elapsed_sec':result.get('elapsed_sec',0)})
        print(f"  -> {result['num_detections']} boxes {result['category_counts']} status={result['status']} {result.get('elapsed_sec',0)}s", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'count':len(summaries),'results':summaries}
    (OUT_DIR/'locate_refine_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DONE', OUT_DIR, flush=True)

if __name__ == '__main__':
    main()
