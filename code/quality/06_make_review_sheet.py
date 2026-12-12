#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, json, time
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
PRED=WF/'hard_cases'/'predicted'; REVIEW=WF/'hard_cases'/'review_needed'
CSV_OUT=REVIEW/'training_hard_cases_label_truth.csv'; JSONL_OUT=REVIEW/'training_hard_cases_label_truth.jsonl'; CONTACT=WF/'reports'/'training_hard_cases_contact_sheet.jpg'; REPORT=WF/'reports'/'review_sheet_report.json'
# compatibility path for old workflow readers
LEGACY=REVIEW/'manual_review_template.csv'

def make_contact(items):
    if not items: return None
    cell_w,cell_h=300,260; cols=5
    rows=(len(items)+cols-1)//cols
    sheet=Image.new('RGB',(cols*cell_w,rows*cell_h),'white')
    for i,it in enumerate(items,1):
        p=REVIEW/it['filename']
        if not p.exists(): continue
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((cell_w,cell_h-55))
            tile=Image.new('RGB',(cell_w,cell_h),'white'); tile.paste(im,((cell_w-im.width)//2,0))
            d=ImageDraw.Draw(tile)
            d.text((6,cell_h-50),f"{i:02d} {it['filename']}",fill=(0,0,0))
            d.text((6,cell_h-32),f"truth={it['label']} pred={it['pred_label']} conf={it['confidence']:.2f}",fill=(0,0,0))
            d.text((6,cell_h-16),it.get('source_quality_label','')[:35],fill=(0,0,0))
            sheet.paste(tile,((i-1)%cols*cell_w,(i-1)//cols*cell_h))
    sheet.save(CONTACT,quality=90); return str(CONTACT)

def main():
    REVIEW.mkdir(parents=True,exist_ok=True)
    items=[]
    for p in sorted(PRED.glob('*.pred.json')):
        it=json.loads(p.read_text(encoding='utf-8'))
        if it.get('is_training_hard_case'): items.append(it)
    with JSONL_OUT.open('w',encoding='utf-8') as f:
        for it in items: f.write(json.dumps(it,ensure_ascii=False)+'\n')
    fields=['image','truth_label','pred_label','prob_good','confidence','fruit_type','source_quality_label','use_for_retrain','notes']
    for out in [CSV_OUT, LEGACY]:
        with out.open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
            for it in items:
                wr.writerow({'image':it['filename'],'truth_label':it['label'],'pred_label':it['pred_label'],'prob_good':f"{it['prob_good']:.4f}",'confidence':f"{it['confidence']:.4f}",'fruit_type':it.get('fruit_type',''),'source_quality_label':it.get('source_quality_label',''),'use_for_retrain':'yes','notes':it.get('grade_reason','')})
    contact=make_contact(items)
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'label_policy':'source/manifest labels are ground truth','training_hard_case_count':len(items),'training_hard_cases_csv':str(CSV_OUT),'legacy_manual_review_template':str(LEGACY),'hard_case_jsonl':str(JSONL_OUT),'contact_sheet':contact}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
