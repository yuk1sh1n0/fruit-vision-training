#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply full human review feedback to LocateAnything inference, safely.

This script treats reports/review_index.csv as the source of truth.
It does NOT delete or overwrite hard_cases/locate_refined baseline outputs.
It loads LocateAnything once, reruns only accepted!=yes rows with review-derived queries,
writes candidates to reports/review_feedback_candidates_*/candidate_locate_refined,
and writes comparison.csv/json for human decision.
"""
import csv, json, os, re, sys, time, gc, shutil
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image, ImageDraw, ImageFont

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
REVIEW_INDEX = WORKFLOW_DIR / "reports" / "review_index.csv"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
BASE_LOC_DIR = WORKFLOW_DIR / "hard_cases" / "locate_refined"
MODEL_DIR = Path(r"D:\date\models\LocateAnything-3B")
REPORT_DIR = WORKFLOW_DIR / "reports" / f"review_feedback_candidates_{time.strftime('%Y%m%d_%H%M%S')}"
CAND_DIR = REPORT_DIR / "candidate_locate_refined"
TMP_DIR = REPORT_DIR / "tmp_resized"

MAX_SIDE = int(os.environ.get("LA_REVIEW_MAX_SIDE", "960"))
MAX_QUERIES_PER_IMAGE = int(os.environ.get("LA_REVIEW_MAX_QUERIES_PER_IMAGE", "4"))
MAX_NEW_TOKENS = int(os.environ.get("LA_REVIEW_MAX_NEW_TOKENS", "768"))
ONLY_IDS = {x.strip() for x in os.environ.get("LA_REVIEW_ONLY_IDS", "").split(",") if x.strip()}

PROFILE = {
    "normal": {"min_area": 60.0, "min_side": 3.0, "max_aspect": 5.0, "nms_iou": 0.45, "max_per_cat": 160, "max_new_tokens": min(1024, MAX_NEW_TOKENS)},
    "dense_single": {"min_area": 18.0, "min_side": 2.0, "max_aspect": 4.8, "nms_iou": 0.32, "max_per_cat": 260, "max_new_tokens": min(1536, MAX_NEW_TOKENS)},
    "tight_box": {"min_area": 40.0, "min_side": 3.0, "max_aspect": 4.2, "nms_iou": 0.30, "max_per_cat": 180, "max_new_tokens": min(1024, MAX_NEW_TOKENS)},
    "negative": {"min_area": 60.0, "min_side": 3.0, "max_aspect": 5.0, "nms_iou": 0.45, "max_per_cat": 80, "max_new_tokens": min(768, MAX_NEW_TOKENS)},
}
DENSE_LABELS = {"blueberry", "grape", "apple", "pear", "orange", "tomato", "plum"}
COLORS = ["#e6194B","#3cb44b","#4363d8","#f58231","#911eb4","#46f0f0","#f032e6","#bcf60c","#fabebe","#008080","#e6beff","#9A6324"]
CANONICAL = ["apple","orange","pear","grape","blueberry","strawberry","peach","tomato","banana","plum","apricot","cherry","raspberry","blackberry","mango","pineapple","watermelon","melon","kiwi","pomegranate","fig","avocado","papaya","dragon fruit","persimmon","lychee","longan","guava","lemon","eggplant","onion","pepper","zucchini"]
ALIASES = {"cherry tomato":"tomato", "tomatoes":"tomato", "oranges":"orange", "apples":"apple", "pears":"pear", "plums":"plum", "red bell pepper":"pepper", "bell pepper":"pepper", "berries":"blueberry", "berry":"blueberry"}

os.environ["LA_FLASH_MODEL"] = str(MODEL_DIR).replace("\\", "/")
os.environ["LA_FLASH_ATTN"] = "sdpa"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(MODEL_DIR))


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
    labels=[]
    for phrase, lab in ALIASES.items():
        if phrase in t and lab not in labels:
            labels.append(lab)
    for lab in CANONICAL:
        if re.search(r"\b" + re.escape(lab) + r"s?\b", t) and lab not in labels:
            labels.append(lab)
    return labels


def labels_from_gpt(gpt):
    labels=[]
    for obj in gpt.get("objects", []) or []:
        for key in ["canonical_label", "en_name", "label", "name", "category"]:
            for lab in labels_from_text(str(obj.get(key) or "")):
                if lab not in labels: labels.append(lab)
    for q in gpt.get("locateanything_queries", []) or []:
        for lab in labels_from_text(str(q)):
            if lab not in labels: labels.append(lab)
    return labels


def plural(label):
    if label == "tomato": return "tomatoes"
    if label == "cherry": return "cherries"
    if label.endswith("s"): return label
    if label.endswith("ch") or label.endswith("sh"): return label + "es"
    if label.endswith("y"): return label[:-1] + "ies"
    return label + "s"


def derive_labels(row, gpt):
    note=(row.get("notes") or "")
    labels=[]
    m=re.search(r"wrong class:\s*([a-z ]+)\s+should be\s+([a-z ]+)", note.lower())
    if m:
        # Put target class first; keep wrong class later only as ambiguity context.
        for lab in labels_from_text(m.group(2)):
            if lab not in labels: labels.append(lab)
        for lab in labels_from_text(m.group(1)):
            if lab not in labels: labels.append(lab)
    for lab in labels_from_text(note):
        if lab not in labels: labels.append(lab)
    counts=parse_counts(row.get("category_counts"))
    for lab,_ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
        lab=str(lab).strip().lower()
        if lab in CANONICAL and lab not in labels: labels.append(lab)
    for lab in labels_from_gpt(gpt):
        if lab not in labels: labels.append(lab)
    return labels[:4] or ["fruit"]


def build_queries(row, gpt):
    note=(row.get("notes") or "")
    nl=note.lower()
    labels=derive_labels(row, gpt)
    main=labels[0]
    pl=plural(main)
    q=[]
    def add(x):
        x=re.sub(r"\s+", " ", x.strip())
        if x and x not in q:
            q.append(x)
    wrong_class = "wrong class" in nl
    too_large = "too large" in nl
    no_result = "no result" in nl or str(row.get("detected_count","")).strip() in {"0", ""}
    incomplete = any(k in nl for k in ["miss", "missing", "incomplete", "不完整", "没被识别", "没识别完整", "很多", "中心"])
    left = "left" in nl or "左" in nl
    right = "right" in nl or "右" in nl
    dark = "dark" in nl or "shadow" in nl or "阴影" in nl

    if wrong_class:
        add(main)
        add(f"all visible {pl}, correct class only")
    elif no_result:
        add(main)
        add(f"all visible {pl}")
        if len(labels) > 1: add("</c>".join(labels[:3]))
    elif too_large:
        add(f"individual {main}, tight bounding boxes, one box per object")
        add(f"small visible {pl}, tight boxes")
    elif incomplete:
        add(main)
        add(f"all visible {pl}, including small and partially occluded ones")
    else:
        add(main)
        if len(labels) > 1: add("</c>".join(labels[:3]))

    if right: add(f"all visible {pl} on the right side of the tree")
    if left: add(f"all visible {pl} on the left side of the tree")
    if dark: add(f"{pl} in dark shadow areas")
    if "center" in nl or "中心" in nl: add(f"all visible {pl} in the center of the image")

    # Keep relevant old queries, but do not let generic fruit lead.
    for old in gpt.get("locateanything_queries", []) or []:
        if len(q) >= MAX_QUERIES_PER_IMAGE: break
        old=str(old)
        low=old.lower()
        if "fruit" in low and not any(lab in low for lab in labels):
            continue
        if any(lab in low for lab in labels):
            add(old)
    return q[:MAX_QUERIES_PER_IMAGE], labels


def load_font(size=18):
    for fp in [r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(fp): return ImageFont.truetype(fp, size)
    return ImageFont.load_default()
FONT = load_font()


def resize_for_infer(img_path):
    img=Image.open(img_path).convert("RGB")
    w,h=img.size
    scale=min(1.0, MAX_SIDE/max(w,h))
    if scale >= 0.999: return img_path,w,h,1.0
    nw,nh=int(round(w*scale)),int(round(h*scale))
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp=TMP_DIR/f"{img_path.stem}_max{MAX_SIDE}.jpg"
    img.resize((nw,nh), Image.Resampling.LANCZOS).save(tmp, quality=94)
    return tmp,w,h,scale


def norm_cat(cat):
    cat=cat.strip().lower().replace(" cluster","").replace(" tree","").replace(" fruit","")
    for needle, canonical in [("blueberr","blueberry"),("apple","apple"),("pear","pear"),("orange","orange"),("tomato","tomato"),("grape","grape"),("strawberr","strawberry"),("peach","peach"),("banana","banana"),("plum","plum"),("pepper","pepper"),("eggplant","eggplant"),("onion","onion"),("zucchini","zucchini")]:
        if needle in cat: return canonical
    return ALIASES.get(cat, cat)


def parse_raw(raw, ow, oh, prof):
    raw_counts=defaultdict(int); none_counts=defaultdict(int); candidates=[]
    for cat, block in re.findall(r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)", raw, flags=re.DOTALL):
        cat=norm_cat(cat)
        if cat in {"fruit","object","vegetable"}: continue
        for inner in re.findall(r"<box>(.*?)</box>", block, flags=re.DOTALL):
            raw_counts[cat]+=1
            if "none" in inner.lower():
                none_counts[cat]+=1; continue
            coords=[int(x) for x in re.findall(r"<(\d+)>", inner)]
            if len(coords)!=4: continue
            x1=coords[0]/999.0*ow; y1=coords[1]/999.0*oh; x2=coords[2]/999.0*ow; y2=coords[3]/999.0*oh
            x1,x2=sorted([max(0.0,min(float(ow),x1)), max(0.0,min(float(ow),x2))])
            y1,y2=sorted([max(0.0,min(float(oh),y1)), max(0.0,min(float(oh),y2))])
            bw=x2-x1; bh=y2-y1; area=bw*bh
            if bw < prof['min_side'] or bh < prof['min_side'] or area < prof['min_area']: continue
            aspect=max(bw/max(bh,1e-6), bh/max(bw,1e-6))
            if aspect > prof['max_aspect']: continue
            candidates.append({"category":cat,"box":{"x1":round(x1,1),"y1":round(y1,1),"x2":round(x2,1),"y2":round(y2,1),"width":round(bw,1),"height":round(bh,1),"area":round(area,1)}})
    return candidates, dict(raw_counts), dict(none_counts)


def iou(a,b):
    x1=max(a['x1'],b['x1']); y1=max(a['y1'],b['y1']); x2=min(a['x2'],b['x2']); y2=min(a['y2'],b['y2'])
    inter=max(0.0,x2-x1)*max(0.0,y2-y1)
    union=a['area']+b['area']-inter
    return inter/union if union>0 else 0.0


def merge_detections(items, prof):
    kept=[]
    for cat in sorted({d['category'] for d in items}):
        boxes=[d for d in items if d['category']==cat]
        boxes.sort(key=lambda d:d['box']['area'], reverse=True)
        chosen=[]
        for d in boxes:
            if all(iou(d['box'], old['box']) <= prof['nms_iou'] for old in chosen):
                chosen.append(d)
            if len(chosen) >= prof['max_per_cat']: break
        chosen.sort(key=lambda d:(d['box']['y1'], d['box']['x1']))
        kept.extend(chosen)
    kept.sort(key=lambda d:(d['category'], d['box']['y1'], d['box']['x1']))
    for i,d in enumerate(kept,1): d['rank']=i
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


def pick_profile(row, labels, gpt):
    note=(row.get('notes') or '').lower()
    if 'too large' in note or 'box' in note: return 'tight_box'
    if str(row.get('detected_count','')).strip() == '0' or 'no result' in note: return 'negative'
    if set(labels) & DENSE_LABELS: return 'dense_single'
    if gpt.get('recommended_action') == 'reject_or_use_as_negative' or not gpt.get('objects'): return 'negative'
    return 'normal'


def read_old(image_id):
    p=BASE_LOC_DIR/f'{image_id}.locate.json'
    d=load_json(p,{}) or {}
    return int(d.get('num_detections') or 0), d.get('category_counts') or {}, d.get('status','missing')


def evaluate(row, labels, old_count, old_counts, new_count, new_counts):
    note=(row.get('notes') or '').lower()
    if 'wrong class' in note:
        target=labels[0]
        return (new_counts.get(target,0)>0 and old_counts.get(target,0)==0), 'target_class_appears' if new_counts.get(target,0)>0 else 'target_absent'
    if 'no result' in note or old_count==0:
        return new_count>0, 'new_nonzero_for_no_result' if new_count>0 else 'still_zero'
    if 'too large' in note or 'box' in note:
        return new_count>0, 'candidate_for_tighter_box_manual_check' if new_count>0 else 'zero_result'
    if any(k in note for k in ['miss','missing','incomplete','不完整','没被识别','没识别完整','很多','中心']):
        return new_count>old_count, 'count_improved' if new_count>old_count else 'count_not_improved'
    return False, 'manual_review_needed'


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True); CAND_DIR.mkdir(parents=True, exist_ok=True); TMP_DIR.mkdir(parents=True, exist_ok=True)
    rows=list(csv.DictReader(REVIEW_INDEX.open('r',encoding='utf-8-sig',newline='')))
    selected=[]
    for r in rows:
        image_id=norm_id(r.get('image_id'))
        if ONLY_IDS and image_id not in ONLY_IDS: continue
        acc=(r.get('accepted') or '').strip().lower()
        if acc != 'yes':
            r['image_id_norm']=image_id; r['accepted_norm']=acc or 'blank'; selected.append(r)
    print(json.dumps({'report_dir':str(REPORT_DIR),'candidate_dir':str(CAND_DIR),'selected':len(selected),'accepted_counts':Counter(r['accepted_norm'] for r in selected),'settings':{'MAX_SIDE':MAX_SIDE,'MAX_QUERIES_PER_IMAGE':MAX_QUERIES_PER_IMAGE,'MAX_NEW_TOKENS':MAX_NEW_TOKENS}},ensure_ascii=False,indent=2), flush=True)

    os.chdir(str(MODEL_DIR))
    import torch
    from batch_utils import load, load_pil, generate_batch_hybrid
    t0=time.time(); load(); print(f'model loaded {time.time()-t0:.1f}s VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)

    comparisons=[]; failures=[]
    for idx,row in enumerate(selected,1):
        image_id=row['image_id_norm']
        gp=GPT_DIR/f'{image_id}.gpt.json'
        gpt=load_json(gp,{}) or {}
        if not gp.exists() or not gpt:
            failures.append({'image_id':image_id,'error':'missing_gpt_json'}); continue
        labels=derive_labels(row,gpt)
        queries, labels = build_queries(row,gpt)
        profile_name=pick_profile(row, labels, gpt); prof=dict(PROFILE[profile_name])
        img_path=GPT_DIR/gpt.get('image', f'{image_id}.jpg')
        if not img_path.exists():
            failures.append({'image_id':image_id,'error':'missing_image','image':str(img_path)}); continue
        old_count, old_counts, old_status = read_old(image_id)
        print(f'[{idx}/{len(selected)}] {image_id} acc={row.get("accepted")} old={old_count} profile={profile_name} labels={labels} queries={queries}', flush=True)
        start=time.time()
        try:
            infer_path,ow,oh,scale=resize_for_infer(img_path)
            raw_records=[]; combined=[]; raw_total=defaultdict(int); none_total=defaultdict(int)
            for q in queries[:MAX_QUERIES_PER_IMAGE]:
                raw=generate_batch_hybrid([(load_pil(str(infer_path)), q)], temperature=0.0, max_new_tokens=prof['max_new_tokens'], scheduler='eager')[0]
                dets, raw_counts, none_counts=parse_raw(raw,ow,oh,prof)
                for d in dets: d['source_query']=q
                raw_records.append({'query':q,'detections':len(dets),'raw_counts':raw_counts,'none_counts':none_counts,'raw_response':raw})
                for k,v in raw_counts.items(): raw_total[k]+=v
                for k,v in none_counts.items(): none_total[k]+=v
                combined.extend(dets)
                if profile_name in {'normal','negative','tight_box'} and dets:
                    break
            final=merge_detections(combined, prof)
            cats=defaultdict(int)
            for d in final: cats[d['category']]+=1
            result={'schema_version':'1.0','image_id':image_id,'image':img_path.name,'image_size':{'width':ow,'height':oh},'model':'LocateAnything-3B','stage':'review_feedback_candidate','review_feedback':{'accepted':row.get('accepted',''),'notes':row.get('notes',''),'old_detected_count':row.get('detected_count',''),'old_category_counts':row.get('category_counts','')},'profile':profile_name,'derived_labels':labels,'queries':queries,'resize_scale_for_inference':scale,'num_detections':len(final),'category_counts':dict(cats),'raw_box_counts':dict(raw_total),'none_box_counts':dict(none_total),'detections':final,'raw_records':raw_records,'status':'done','elapsed_sec':round(time.time()-start,1)}
            out_json=CAND_DIR/f'{image_id}.locate.json'; out_csv=CAND_DIR/f'{image_id}.locate.csv'; out_img=CAND_DIR/f'{image_id}_refined_annotated.jpg'
            out_json.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            with out_csv.open('w',newline='',encoding='utf-8-sig') as f:
                wr=csv.DictWriter(f, fieldnames=['image','rank','category','x1','y1','x2','y2','width','height','area','source_query'])
                wr.writeheader()
                for d in final: wr.writerow({'image':img_path.name,'rank':d['rank'],'category':d['category'],**d['box'],'source_query':d.get('source_query','')})
            draw(Image.open(img_path).convert('RGB'), final).save(out_img, quality=95)
            improved, reason=evaluate(row, labels, old_count, old_counts, len(final), dict(cats))
            comp={'image_id':image_id,'accepted':row.get('accepted',''),'notes':row.get('notes',''),'old_count':old_count,'new_count':len(final),'old_counts':old_counts,'new_counts':dict(cats),'derived_labels':labels,'queries':queries,'profile':profile_name,'candidate_improved':improved,'decision_reason':reason,'old_annotated':str(BASE_LOC_DIR/f'{image_id}_refined_annotated.jpg'),'candidate_annotated':str(out_img),'candidate_json':str(out_json)}
            comparisons.append(comp)
            print(f'  -> new={len(final)} {dict(cats)} improved={improved} {reason} {result["elapsed_sec"]}s', flush=True)
        except Exception as e:
            failures.append({'image_id':image_id,'error':repr(e)})
            print(f'  !! failed {image_id}: {e!r}', flush=True)
        gc.collect(); torch.cuda.empty_cache()

    (REPORT_DIR/'comparison.json').write_text(json.dumps(comparisons,ensure_ascii=False,indent=2),encoding='utf-8')
    (REPORT_DIR/'failures.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2),encoding='utf-8')
    with (REPORT_DIR/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['image_id','accepted','old_count','new_count','candidate_improved','decision_reason','notes','old_counts','new_counts','derived_labels','queries','profile','old_annotated','candidate_annotated','candidate_json']
        wr=csv.DictWriter(f, fieldnames=fields); wr.writeheader()
        for r in comparisons:
            wr.writerow({k: json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(dict,list)) else r.get(k,'') for k in fields})
    manifest={'done':True,'report_dir':str(REPORT_DIR),'candidate_dir':str(CAND_DIR),'selected':len(selected),'compared':len(comparisons),'improved':sum(1 for r in comparisons if r['candidate_improved']),'failed':len(failures)}
    (REPORT_DIR/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2), flush=True)

if __name__=='__main__':
    main()
