#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict Bing top-up downloader for real fruit/orchard photos.
Appends to real_photo_sources.jsonl until clean manifest can reach 100.
"""
import hashlib, html, json, re, shutil, time
from pathlib import Path
from urllib.parse import quote_plus
import requests
from PIL import Image, ImageOps

WORKFLOW_DIR = Path(r"D:\date\contemporary file\locateanything_pro_workflow")
PHOTO_DIR = WORKFLOW_DIR / "hard_cases" / "_vision_resized" / "real_photo_100"
GPT_DIR = WORKFLOW_DIR / "hard_cases" / "gpt_labeled"
MANIFEST = PHOTO_DIR / "real_photo_sources.jsonl"
RAW_DIR = PHOTO_DIR / "raw_downloads_bing_strict"
MAX_SIDE = 1280
TARGET_CLEAN = 100
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36"
BAD = re.compile(r"(png transparent|transparent images|pngall|clipart|icon|logo|vector|illustration|drawing|painting|cartoon|game|online|仙境|傳說|电竞|電子競技|toilet|sign|sticker|牛たん|yoshinoya|appcenter|bignox|wallpaper|ai.generated|midjourney|stable.?diffusion|render|3d|freepng|pngimg|kindpng)", re.I)
HINTS = {
  'apple': re.compile(r"(apple|apples|orchard|malus)", re.I),
  'orange': re.compile(r"(orange|oranges|citrus|mandarin|tangerine|orchard)", re.I),
  'pear': re.compile(r"(pear|pears|pyrus|orchard)", re.I),
  'peach': re.compile(r"(peach|peaches|nectarine|orchard)", re.I),
  'grape': re.compile(r"(grape|grapes|vine|vineyard)", re.I),
  'blueberry': re.compile(r"(blueberry|blueberries|berry|bush)", re.I),
  'strawberry': re.compile(r"(strawberry|strawberries|field|plant)", re.I),
  'tomato': re.compile(r"(tomato|tomatoes|plant)", re.I),
  'banana': re.compile(r"(banana|bananas|plantation|bunch)", re.I),
}
QUERIES = []
for label, terms in {
 'apple':['apple orchard real photo apples tree', 'site:pexels.com apple orchard apples tree', 'site:pixabay.com apple tree fruit photo'],
 'orange':['orange tree fruit real photo citrus orchard', 'site:pexels.com orange tree fruit', 'site:pixabay.com oranges tree fruit'],
 'pear':['pear tree fruit real photo orchard', 'site:pixabay.com pear tree fruit photo', 'site:pexels.com pear fruit tree'],
 'peach':['peach orchard fruit real photo', 'peaches on tree real photograph', 'site:pixabay.com peach tree fruit'],
 'grape':['grapes on vine vineyard real photo', 'site:pexels.com grapes vine vineyard', 'site:pixabay.com grapes vine fruit'],
 'blueberry':['blueberries on bush real photo', 'blueberry bush fruit photograph', 'site:pixabay.com blueberries bush'],
 'strawberry':['strawberries on plant field real photo', 'strawberry field fruit photograph', 'site:pexels.com strawberry plant'],
 'tomato':['tomatoes on plant real photo', 'tomato plant fruit photograph', 'site:pixabay.com tomatoes plant'],
 'banana':['banana bunch tree real photo', 'banana plantation fruit photograph', 'site:pexels.com banana bunch'],
}.items():
    for q in terms: QUERIES.append((label,q))

def records():
    out=[]
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding='utf-8').splitlines():
            if line.strip(): out.append(json.loads(line))
    return out

def clean_count(recs):
    n=0
    for r in recs:
        text=' '.join(str(r.get(k,'')) for k in ['title','image_url','source_page','description','query'])
        if not BAD.search(text) and HINTS.get(r.get('source_label',''), re.compile(r'fruit',re.I)).search(text):
            p=Path(r.get('local_resized_path',''))
            if p.exists() and p.stat().st_size>30000: n+=1
    return n

def search(label,q,first):
    url=f"https://www.bing.com/images/search?q={quote_plus(q)}&first={first}&qft=+filterui:photo-photo"
    r=requests.get(url,headers={'User-Agent':UA,'Accept-Language':'en-US,en;q=0.8'},timeout=30); r.raise_for_status()
    items=[]
    for m in re.finditer(r"m=\"(\{.*?\})\"", r.text):
        try: d=json.loads(html.unescape(m.group(1)))
        except Exception: continue
        img=d.get('murl') or d.get('turl'); page=d.get('purl') or d.get('surl') or ''; title=html.unescape(d.get('t',''))
        if img: items.append({'source_label':label,'query':q,'search_url':url,'image_url':img,'source_page':page,'title':title})
    return items

def ok_item(it):
    text=' '.join(str(it.get(k,'')) for k in ['title','image_url','source_page','query'])
    return it.get('image_url','').startswith(('http://','https://')) and not BAD.search(text) and HINTS[it['source_label']].search(text)

def download(url,dest):
    with requests.get(url,headers={'User-Agent':UA,'Referer':'https://www.bing.com/'},timeout=35,stream=True) as r:
        r.raise_for_status(); ct=r.headers.get('Content-Type','').lower()
        if 'image' not in ct and not re.search(r'\.(jpg|jpeg|png)(\?|$)',url,re.I): raise ValueError('not image')
        tmp=dest.with_suffix('.download'); size=0
        with tmp.open('wb') as f:
            for c in r.iter_content(131072):
                if c:
                    size+=len(c)
                    if size>15*1024*1024: raise ValueError('too large')
                    f.write(c)
        if size<30000: raise ValueError('too small')
        tmp.replace(dest)

def resize(src,dst):
    with Image.open(src) as im:
        im=ImageOps.exif_transpose(im).convert('RGB'); w,h=im.size
        if w<500 or h<350: raise ValueError(f'dim too small {w}x{h}')
        # reject very transparent/synthetic already converted impossible; dimension/file filter only
        scale=min(1.0,MAX_SIDE/max(w,h))
        if scale<1: im=im.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS)
        im.save(dst,quality=92,optimize=True)
        return {'width':im.size[0],'height':im.size[1],'original_width':w,'original_height':h}

def main():
    PHOTO_DIR.mkdir(parents=True,exist_ok=True); RAW_DIR.mkdir(exist_ok=True); GPT_DIR.mkdir(parents=True,exist_ok=True)
    recs=records(); urls={r.get('image_url') for r in recs}; hashes={r.get('sha256') for r in recs if r.get('sha256')}
    print('starting total',len(recs),'estimated_clean',clean_count(recs),flush=True)
    cands=[]
    for label,q in QUERIES:
        for first in [0,35,70,105]:
            try: cands += search(label,q,first)
            except Exception as e: print('search fail',q,first,type(e).__name__,e,flush=True)
            time.sleep(0.6)
    print('candidates',len(cands),flush=True)
    added=0
    for it in cands:
        if clean_count(recs)>=TARGET_CLEAN: break
        if it['image_url'] in urls or not ok_item(it): continue
        image_id=f"real_{len(recs)+1:04d}"; raw=RAW_DIR/f'{image_id}.img'; out=PHOTO_DIR/f'{image_id}.jpg'; gpt=GPT_DIR/f'{image_id}.jpg'
        try:
            download(it['image_url'],raw); sha=hashlib.sha256(raw.read_bytes()).hexdigest()
            if sha in hashes: continue
            size=resize(raw,out); shutil.copy2(out,gpt)
            rec={**it,'image_id':image_id,'image':f'{image_id}.jpg','local_resized_path':str(out),'workflow_image_path':str(gpt),'resized_size':size,'sha256':sha,'source':'Bing strict photo search; label-specific keyword filter; non-photo/AI/render/PNG filters','real_photo_reason':'Search query and metadata indicate real photograph; source URL retained; obvious AI/render/illustration/PNG/game results filtered'}
            with MANIFEST.open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
            recs.append(rec); urls.add(it['image_url']); hashes.add(sha); added+=1
            print('accepted',clean_count(recs),'clean/',len(recs),'total',image_id,it['source_label'],it.get('title','')[:70],flush=True)
        except Exception as e:
            print('skip',image_id,type(e).__name__,e,flush=True)
    summary={'total_records':len(recs),'estimated_clean':clean_count(recs),'added':added,'complete':clean_count(recs)>=TARGET_CLEAN}
    (PHOTO_DIR/'bing_strict_topup_report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if not summary['complete']: raise SystemExit(2)
if __name__=='__main__': main()
