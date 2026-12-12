#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, shutil, time, json
from pathlib import Path

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
MAN=WF/'manifests'/'source_manifest.csv'
REVIEW=WF/'hard_cases'/'review_needed'/'manual_review_template.csv'
LOG=WF/'reports'/'apply_review_corrections_20260730.json'

def normalize_correct(x):
    s=str(x or '').strip().lower()
    if not s: return ''
    if s in {'good','good_harvestable','good_harvestable_real_scene','fresh','ripe_good','perfect'}:
        return 'good_harvestable' if s=='good' else s
    if s in {'bad','rotten','moldy','blemished','bruised','overripe','unripe','imperfect'}:
        return 'imperfect' if s=='bad' else s
    return s

def main():
    if not REVIEW.exists():
        raise SystemExit('review csv not found')
    rev=list(csv.DictReader(REVIEW.open('r',encoding='utf-8-sig',newline='')))
    corrections={r['image']:normalize_correct(r.get('correct_label')) for r in rev if normalize_correct(r.get('correct_label'))}
    backup=MAN.parent/f'source_manifest_before_apply_review_20260730_{int(time.time())}.csv'
    shutil.copy2(MAN,backup)
    rows=list(csv.DictReader(MAN.open('r',encoding='utf-8-sig',newline='')))
    fields=list(rows[0].keys()) if rows else []
    changed=[]
    for r in rows:
        if r.get('filename') in corrections:
            old=r.get('quality_label','')
            new=corrections[r['filename']]
            r['quality_label']=new
            changed.append({'filename':r['filename'],'old_quality_label':old,'new_quality_label':new})
    with MAN.open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(rows)
    out={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'changed_count':len(changed),'changed':changed,'backup':str(backup)}
    LOG.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
