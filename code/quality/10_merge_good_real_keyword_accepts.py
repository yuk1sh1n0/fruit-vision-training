#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, hashlib, json, shutil, time
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
MAIN=WF/'images'; MAN=WF/'manifests'/'source_manifest.csv'
STAGE=WF/'_staging_good_real_fruit_keyword_inaturalist_20260730'
SIMG=STAGE/'images'; SMAN=STAGE/'staging_manifest.csv'
RAW_OUT=WF/'raw_downloads'/'merged_good_real_keyword_inaturalist_20260730'
CONTACT=WF/'manifests'/'good_real_keyword_added_contact_20260730.jpg'
LOG=WF/'reports'/'merge_good_real_keyword_inaturalist_20260730.json'
RAW_OUT.mkdir(parents=True,exist_ok=True)
ACCEPT_NUMS={3,5,26,29,35}
FIELDS=['filename','fruit_type','quality_label','query','title','source_url','page_url','domain','sha256','width','height','saved_path','raw_path','downloaded_at','batch']
BATCH='merged_good_real_keyword_inaturalist_20260730'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stage_num(name): return int(name.split('_')[2])
def next_num():
    nums=[]
    for p in MAIN.glob('quality_*.jpg'):
        try: nums.append(int(p.stem.split('_')[1]))
        except Exception: pass
    return max(nums or [0])+1
def make_contact(paths):
    if not paths: return
    cell_w,cell_h=300,260; cols=5
    sheet=Image.new('RGB',(cols*cell_w,((len(paths)+cols-1)//cols)*cell_h),'white')
    for i,p in enumerate(paths,1):
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((cell_w,cell_h-34))
            tile=Image.new('RGB',(cell_w,cell_h),'white'); tile.paste(im,((cell_w-im.width)//2,0))
            d=ImageDraw.Draw(tile); d.text((6,cell_h-28),f'{i:02d} {p.name}',fill=(0,0,0))
            sheet.paste(tile,((i-1)%cols*cell_w,(i-1)//cols*cell_h))
    sheet.save(CONTACT,quality=92)
# backup manifest
backup=MAN.parent/f'source_manifest_before_merge_good_real_keyword_20260730_{int(time.time())}.csv'
shutil.copy2(MAN,backup)
rows=list(csv.DictReader(MAN.open('r',encoding='utf-8-sig',newline=''))) if MAN.exists() and MAN.stat().st_size else []
existing={r.get('sha256') for r in rows if r.get('sha256')}
stage_rows=list(csv.DictReader(SMAN.open('r',encoding='utf-8-sig',newline='')))
by={r['stage_filename']:r for r in stage_rows}
n=next_num(); added=[]; appended=[]; rejected=[]
for p in sorted(SIMG.glob('*.jpg'), key=lambda x:stage_num(x.name)):
    sn=stage_num(p.name)
    if sn not in ACCEPT_NUMS:
        rejected.append(p.name); continue
    h0=sha(p)
    if h0 in existing: continue
    with Image.open(p) as im:
        im=ImageOps.exif_transpose(im).convert('RGB'); w,h=im.size
        out=MAIN/f'quality_{n:04d}.jpg'; im.save(out,'JPEG',quality=92,optimize=True)
    raw_dest=RAW_OUT/f'raw_{n:04d}.jpg'; shutil.copy2(p,raw_dest)
    sr=by[p.name]
    row={'filename':out.name,'fruit_type':sr.get('fruit_type','fruit'),'quality_label':'good_harvestable_real_scene','query':sr.get('query','iNaturalist keyword real fruit'),'title':sr.get('title','iNaturalist observation'),'source_url':sr.get('source_url',''),'page_url':sr.get('page_url',''),'domain':'inaturalist.org','sha256':sha(out),'width':str(w),'height':str(h),'saved_path':str(out),'raw_path':str(raw_dest),'downloaded_at':time.strftime('%Y-%m-%d %H:%M:%S'),'batch':BATCH}
    rows.append(row); appended.append(row); added.append(out); existing.add(row['sha256']); n+=1
with MAN.open('w',encoding='utf-8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=FIELDS); wr.writeheader(); wr.writerows(rows)
make_contact(added)
invalid=[]
for p in MAIN.glob('quality_*.jpg'):
    try:
        with Image.open(p) as im: im.verify()
    except Exception as e: invalid.append((p.name,repr(e)))
report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'accepted_stage_numbers':sorted(ACCEPT_NUMS),'added':len(added),'added_files':[p.name for p in added],'rejected_count':len(rejected),'backup':str(backup),'contact':str(CONTACT),'invalid':invalid,'images_total':len(list(MAIN.glob('quality_*.jpg'))),'manifest_rows':len(rows)}
LOG.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
