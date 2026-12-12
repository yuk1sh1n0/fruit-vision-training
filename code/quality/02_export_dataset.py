#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, json, shutil, hashlib, time
from pathlib import Path
from PIL import Image

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
PENDING=WF/'hard_cases'/'pending'
DS=WF/'datasets'/'v1_seed'
IMG_OUT=DS/'images'; LAB_OUT=DS/'labels_json'
ANN=DS/'annotations.jsonl'; REPORT=WF/'reports'/'export_dataset_report.json'
GOOD={'good_harvestable','good_harvestable_real_scene','fresh','ripe_good','perfect'}
BAD={'rotten','moldy','blemished','bruised','overripe','unripe','imperfect','unknown_user_kept'}

def norm(label):
    s=str(label or '').strip().lower()
    if s in GOOD: return 'good'
    if s in BAD: return 'bad'
    if 'good' in s or 'fresh' in s or 'harvest' in s: return 'good'
    return 'bad'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    IMG_OUT.mkdir(parents=True, exist_ok=True); LAB_OUT.mkdir(parents=True, exist_ok=True)
    items=[]; skipped=[]
    for jp in sorted(PENDING.glob('*.pending.json')):
        data=json.loads(jp.read_text(encoding='utf-8'))
        src=Path(data['image_path'])
        if not src.exists(): skipped.append({'json':jp.name,'reason':'missing image'}); continue
        with Image.open(src) as im:
            w,h=im.size
        meta=data.get('manifest') or {}
        label=norm(meta.get('quality_label'))
        dst=IMG_OUT/src.name
        shutil.copy2(src,dst)
        item={'schema_version':'1.0','image_id':src.stem,'image':f'images/{src.name}','filename':src.name,'label':label,'label_id':1 if label=='good' else 0,'source_quality_label':meta.get('quality_label',''),'fruit_type':meta.get('fruit_type','fruit'),'width':w,'height':h,'sha256':sha(dst),'source_url':meta.get('source_url',''),'page_url':meta.get('page_url',''),'domain':meta.get('domain',''),'source_image_path':data.get('source_image_path','')}
        (LAB_OUT/f'{src.stem}.label.json').write_text(json.dumps(item,ensure_ascii=False,indent=2),encoding='utf-8')
        items.append(item)
    with ANN.open('w',encoding='utf-8') as f:
        for it in items: f.write(json.dumps(it,ensure_ascii=False)+'\n')
    counts={k:sum(1 for it in items if it['label']==k) for k in ['good','bad']}
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'exported':len(items),'label_counts':counts,'skipped':skipped,'annotations':str(ANN)}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
