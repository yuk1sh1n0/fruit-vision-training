#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, json, shutil, hashlib, time
from pathlib import Path
from PIL import Image

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
IMG=WF/'images'
MAN=WF/'manifests'/'source_manifest.csv'
OUT=WF/'hard_cases'/'pending'
REPORT=WF/'reports'/'collect_current_images_report.json'
FIELDS=['filename','fruit_type','quality_label','query','title','source_url','page_url','domain','sha256','width','height','saved_path','raw_path','downloaded_at','batch']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows=list(csv.DictReader(MAN.open('r',encoding='utf-8-sig',newline=''))) if MAN.exists() and MAN.stat().st_size else []
    by={r.get('filename'):r for r in rows}
    collected=[]; invalid=[]; missing_manifest=[]
    for p in sorted(IMG.glob('quality_*.jpg')):
        try:
            with Image.open(p) as im:
                w,h=im.size; im.verify()
        except Exception as e:
            invalid.append({'image':p.name,'error':repr(e)}); continue
        dst=OUT/p.name
        shutil.copy2(p,dst)
        meta=by.get(p.name)
        if not meta:
            missing_manifest.append(p.name)
            meta={k:'' for k in FIELDS}; meta.update({'filename':p.name,'quality_label':'unknown_user_kept','fruit_type':'fruit','sha256':sha(p),'width':str(w),'height':str(h),'saved_path':str(p)})
        item={'schema_version':'1.0','image_id':p.stem,'image':p.name,'image_path':str(dst),'source_image_path':str(p),'manifest':meta,'status':'pending_export','created_at':time.strftime('%Y-%m-%d %H:%M:%S')}
        (OUT/f'{p.stem}.pending.json').write_text(json.dumps(item,ensure_ascii=False,indent=2),encoding='utf-8')
        collected.append(p.name)
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'collected_count':len(collected),'invalid':invalid,'missing_manifest':missing_manifest,'pending_dir':str(OUT)}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
