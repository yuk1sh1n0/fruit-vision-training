#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, hashlib, io, json, shutil, time
from pathlib import Path
import requests
from PIL import Image, ImageOps, ImageDraw

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
MAIN=WF/'images'; MAN=WF/'manifests'/'source_manifest.csv'
STAGE=WF/'_staging_good_real_orchard_inaturalist_20260730'
SIMG=STAGE/'images'; RAW=STAGE/'raw_downloads'; SMAN=STAGE/'staging_manifest.csv'
CONTACT=WF/'manifests'/'good_real_orchard_inaturalist_staging_contact_20260730.jpg'
LOG=WF/'reports'/'stage_good_real_orchard_inaturalist_20260730_log.json'
for d in (SIMG,RAW,WF/'manifests',WF/'reports'): d.mkdir(parents=True,exist_ok=True)
if SIMG.exists(): shutil.rmtree(SIMG)
if RAW.exists(): shutil.rmtree(RAW)
SIMG.mkdir(parents=True,exist_ok=True); RAW.mkdir(parents=True,exist_ok=True)

TARGET=40
PER_TAXON_MAX=4
# cultivated or common fruit taxa; iNaturalist photos are user field/observation photos, not AI generated.
TAXA=[
 ('apple',56063,'Malus domestica'),('orange',128814,'Citrus sinensis'),('pear',56062,'Pyrus communis'),
 ('peach',54815,'Prunus persica'),('grape',47614,'Vitis vinifera'),('fig',55826,'Ficus carica'),
 ('pomegranate',58373,'Punica granatum'),('persimmon',50548,'Diospyros kaki'),('lemon',123138,'Citrus limon'),
 ('apricot',54816,'Prunus armeniaca'),('plum',54818,'Prunus domestica'),('mango',56721,'Mangifera indica')]
FIELDS=['stage_filename','fruit_type','quality_label','query','title','source_url','page_url','domain','sha256','width','height','stage_path','raw_path','downloaded_at','batch']
BATCH='staging_good_real_orchard_inaturalist_20260730'
s=requests.Session(); s.headers.update({'User-Agent':'Hermes real orchard fruit dataset curation'})

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read_manifest_hashes():
    hs=set()
    if MAN.exists() and MAN.stat().st_size:
        for r in csv.DictReader(MAN.open('r',encoding='utf-8-sig',newline='')):
            if r.get('sha256'): hs.add(r['sha256'])
    for p in MAIN.glob('quality_*.jpg'):
        try: hs.add(sha_file(p))
        except Exception: pass
    return hs
def photo_url(photo):
    u=photo.get('url') or ''
    return u.replace('square.','large.').replace('small.','large.').replace('medium.','large.')
def valid(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            w,h=im.size
            if min(w,h)<350 or max(w/h,h/w)>2.8: return None
            return im.copy(),w,h
    except Exception: return None
def make_contact(paths):
    cell_w,cell_h=260,235; cols=5
    rows=(len(paths)+cols-1)//cols
    sheet=Image.new('RGB',(cols*cell_w,rows*cell_h),'white')
    for i,p in enumerate(paths,1):
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((cell_w,cell_h-36))
            tile=Image.new('RGB',(cell_w,cell_h),'white'); tile.paste(im,((cell_w-im.width)//2,0))
            d=ImageDraw.Draw(tile); d.text((6,cell_h-30),f'{i:02d} {p.name}',fill=(0,0,0))
            sheet.paste(tile,((i-1)%cols*cell_w,(i-1)//cols*cell_h))
    sheet.save(CONTACT,quality=92)

existing=read_manifest_hashes(); rows=[]; stage_i=1; counts={}
for fruit,taxon_id,taxon in TAXA:
    if len(rows)>=TARGET: break
    counts.setdefault(fruit,0)
    for page in range(1,8):
        if len(rows)>=TARGET or counts[fruit]>=PER_TAXON_MAX: break
        params={'taxon_id':taxon_id,'photos':'true','quality_grade':'research','order_by':'observed_on','order':'desc','per_page':30,'page':page}
        try:
            js=s.get('https://api.inaturalist.org/v1/observations',params=params,timeout=25)
            js.raise_for_status(); data=js.json()
        except Exception as e:
            print('API_FAIL',fruit,page,repr(e),flush=True); continue
        for obs in data.get('results',[]):
            if len(rows)>=TARGET or counts[fruit]>=PER_TAXON_MAX: break
            photos=obs.get('photos') or []
            if not photos: continue
            url=photo_url(photos[0]); oid=obs.get('id')
            if not url: continue
            try:
                r=s.get(url,timeout=25); r.raise_for_status(); content=r.content
            except Exception: continue
            if sha_bytes(content) in existing: continue
            load=valid(content)
            if not load: continue
            im,w,h=load
            out=SIMG/f'stage_good_real_{stage_i:03d}_{fruit}.jpg'
            im.save(out,'JPEG',quality=92,optimize=True)
            h=sha_file(out)
            if h in existing:
                out.unlink(missing_ok=True); continue
            raw=RAW/f'raw_stage_good_real_{stage_i:03d}_{fruit}.jpg'; raw.write_bytes(content)
            row={'stage_filename':out.name,'fruit_type':fruit,'quality_label':'good_harvestable_real_scene','query':f'iNaturalist taxon_id={taxon_id} {taxon}; user field observation; orchard/tree/plant context required by review','title':f'iNaturalist observation {oid}: {taxon}','source_url':url,'page_url':f'https://www.inaturalist.org/observations/{oid}','domain':'inaturalist.org','sha256':h,'width':str(w),'height':str(h),'stage_path':str(out),'raw_path':str(raw),'downloaded_at':time.strftime('%Y-%m-%d %H:%M:%S'),'batch':BATCH}
            rows.append(row); existing.add(h); counts[fruit]+=1
            print('STAGE',len(rows),out.name,fruit,w,h,row['page_url'],flush=True)
            stage_i+=1
with SMAN.open('w',encoding='utf-8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=FIELDS); wr.writeheader(); wr.writerows(rows)
make_contact(sorted(SIMG.glob('*.jpg')))
report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'staged':len(rows),'counts':counts,'stage':str(STAGE),'manifest':str(SMAN),'contact':str(CONTACT),'source_policy':'iNaturalist user observation photos only; no Bing/stock/AI sources'}
LOG.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
