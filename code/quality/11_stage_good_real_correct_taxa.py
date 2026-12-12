#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, hashlib, io, json, shutil, time
from pathlib import Path
import requests
from PIL import Image, ImageOps, ImageDraw

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
MAIN=WF/'images'; MAN=WF/'manifests'/'source_manifest.csv'
STAGE=WF/'_staging_good_real_inaturalist_correct_taxa_20260730'
SIMG=STAGE/'images'; RAW=STAGE/'raw_downloads'; SMAN=STAGE/'staging_manifest.csv'
CONTACT=WF/'manifests'/'good_real_inaturalist_correct_taxa_contact_20260730.jpg'
LOG=WF/'reports'/'stage_good_real_inaturalist_correct_taxa_20260730_log.json'
if STAGE.exists(): shutil.rmtree(STAGE)
for d in (SIMG,RAW,WF/'manifests',WF/'reports'): d.mkdir(parents=True,exist_ok=True)
# Correct iNaturalist taxon IDs found via /v1/taxa. Use species IDs only; filter returned taxon names.
TAXA=[
 ('peach',78755,'Prunus persica'),('pomegranate',58300,'Punica granatum'),('persimmon',83468,'Diospyros kaki'),
 ('plum',63735,'Prunus domestica'),('mango',48872,'Mangifera indica'),('lemon',331124,'Citrus'),('apricot',135331,'Prunus armeniaca'),
 ('nectarine',135421,'Prunus persica'),('damson',204393,'Prunus insititia'),('american_plum',48629,'Prunus americana')]
TARGET=35; PER_TAXON=5
FIELDS=['stage_filename','fruit_type','quality_label','query','title','source_url','page_url','domain','sha256','width','height','stage_path','raw_path','downloaded_at','batch']
BATCH='staging_good_real_inaturalist_correct_taxa_20260730'
s=requests.Session(); s.headers.update({'User-Agent':'Hermes real orchard fruit correct taxa curation'})
def sha_file(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def existing_hashes():
    hs=set()
    if MAN.exists() and MAN.stat().st_size:
        for r in csv.DictReader(MAN.open('r',encoding='utf-8-sig',newline='')):
            if r.get('sha256'): hs.add(r['sha256'])
    for p in MAIN.glob('quality_*.jpg'):
        try: hs.add(sha_file(p))
        except Exception: pass
    return hs
def purl(photo):
    u=photo.get('url') or ''
    return u.replace('square.','large.').replace('small.','large.').replace('medium.','large.')
def valid(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im=ImageOps.exif_transpose(im).convert('RGB'); w,h=im.size
            if min(w,h)<350 or max(w/h,h/w)>2.8: return None
            return im.copy(),w,h
    except Exception: return None
def make_contact(paths):
    if not paths: return
    cell_w,cell_h=260,235; cols=5; rows=(len(paths)+cols-1)//cols
    sheet=Image.new('RGB',(cols*cell_w,rows*cell_h),'white')
    for i,p in enumerate(paths,1):
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((cell_w,cell_h-36))
            tile=Image.new('RGB',(cell_w,cell_h),'white'); tile.paste(im,((cell_w-im.width)//2,0))
            d=ImageDraw.Draw(tile); d.text((6,cell_h-30),f'{i:02d} {p.name}',fill=(0,0,0))
            sheet.paste(tile,((i-1)%cols*cell_w,(i-1)//cols*cell_h))
    sheet.save(CONTACT,quality=92)
seen=existing_hashes(); rows=[]; counts={}; idx=1
for fruit,taxon_id,expected in TAXA:
    if len(rows)>=TARGET: break
    counts[fruit]=0
    for page in range(1,10):
        if len(rows)>=TARGET or counts[fruit]>=PER_TAXON: break
        params={'taxon_id':taxon_id,'photos':'true','quality_grade':'research,needs_id','order_by':'observed_on','order':'desc','per_page':30,'page':page}
        try:
            rr=s.get('https://api.inaturalist.org/v1/observations',params=params,timeout=25); rr.raise_for_status(); js=rr.json()
        except Exception as e:
            print('API_FAIL',fruit,page,repr(e),flush=True); continue
        for obs in js.get('results',[]):
            if len(rows)>=TARGET or counts[fruit]>=PER_TAXON: break
            tax=(obs.get('taxon') or {}).get('name','')
            if expected.split()[0] not in tax and not (expected=='Citrus' and 'Citrus' in tax):
                continue
            photos=obs.get('photos') or []
            if not photos: continue
            url=purl(photos[0]); oid=obs.get('id')
            try:
                r=s.get(url,timeout=25); r.raise_for_status(); data=r.content
            except Exception: continue
            if sha_bytes(data) in seen: continue
            load=valid(data)
            if not load: continue
            im,w,h=load
            out=SIMG/f'stage_taxa_{idx:03d}_{fruit}.jpg'; im.save(out,'JPEG',quality=92,optimize=True)
            hsh=sha_file(out)
            if hsh in seen: out.unlink(missing_ok=True); continue
            raw=RAW/f'raw_stage_taxa_{idx:03d}_{fruit}.jpg'; raw.write_bytes(data)
            row={'stage_filename':out.name,'fruit_type':fruit,'quality_label':'good_harvestable_real_scene','query':f'iNaturalist taxon_id={taxon_id} expected={expected}','title':f'iNaturalist observation {oid}: {tax}','source_url':url,'page_url':f'https://www.inaturalist.org/observations/{oid}','domain':'inaturalist.org','sha256':hsh,'width':str(w),'height':str(h),'stage_path':str(out),'raw_path':str(raw),'downloaded_at':time.strftime('%Y-%m-%d %H:%M:%S'),'batch':BATCH}
            rows.append(row); seen.add(hsh); counts[fruit]+=1
            print('STAGE',len(rows),out.name,fruit,w,h,row['page_url'],tax,flush=True)
            idx+=1
with SMAN.open('w',encoding='utf-8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=FIELDS); wr.writeheader(); wr.writerows(rows)
make_contact(sorted(SIMG.glob('*.jpg')))
report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'staged':len(rows),'counts':counts,'stage':str(STAGE),'manifest':str(SMAN),'contact':str(CONTACT),'source_policy':'iNaturalist correct species/hybrid taxa; staged only'}
LOG.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
