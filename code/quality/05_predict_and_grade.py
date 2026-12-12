#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, time, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
DS=WF/'datasets'/'v1_seed'; MODEL=WF/'models'/'baseline_numpy_v2_label_truth.npz'
PRED=WF/'hard_cases'/'predicted'; REVIEW=WF/'hard_cases'/'review_needed'; REPORT=WF/'reports'/'predict_and_grade_report.json'
IMG_SIZE=128; TH=0.65

def read_jsonl(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-40,40)))
def features(img_path):
    im=Image.open(img_path); im=ImageOps.exif_transpose(im).convert('RGB').resize((IMG_SIZE,IMG_SIZE))
    arr=np.asarray(im).astype(np.float32)/255.0; mean=arr.mean(axis=(0,1)); std=arr.std(axis=(0,1))
    gray=np.asarray(im.convert('L')).astype(np.float32)/255.0; bright=np.array([(gray<0.2).mean(),(gray>0.8).mean(),gray.mean(),gray.std()],dtype=np.float32)
    edges=np.asarray(im.convert('L').filter(ImageFilter.FIND_EDGES)).astype(np.float32)/255.0; tex=np.array([edges.mean(),edges.std(),np.percentile(edges,90)],dtype=np.float32)
    hsv=np.asarray(im.convert('HSV')).astype(np.float32); h=hsv[:,:,0]/255.0; s=hsv[:,:,1]/255.0; v=hsv[:,:,2]/255.0
    hsvf=np.array([h.mean(),h.std(),s.mean(),s.std(),v.mean(),v.std(),(s>0.5).mean(),(v<0.35).mean()],dtype=np.float32)
    c=arr[40:88,40:88].mean(axis=(0,1)); diff=np.abs(c-mean); hist=[]
    for ch in range(3): hist.extend(np.histogram(arr[:,:,ch],bins=12,range=(0,1),density=True)[0].tolist())
    grid=[]
    for gy in range(4):
        for gx in range(4):
            patch=arr[gy*32:(gy+1)*32,gx*32:(gx+1)*32]
            grid.extend(patch.mean(axis=(0,1)).tolist()); grid.append(float(np.asarray(patch.mean(axis=2)<0.25).mean()))
    return np.concatenate([mean,std,bright,tex,hsvf,diff,np.array(hist,dtype=np.float32),np.array(grid,dtype=np.float32)]).astype(np.float32)
def grade(correct, conf):
    if correct and conf>=0.80: return 'A','label-truth: model matches source label with high confidence'
    if correct: return 'B','label-truth: model matches source label with moderate/low confidence'
    return 'C','label-truth: model prediction is wrong; add as training hard case, do not override label'
def main():
    PRED.mkdir(parents=True,exist_ok=True); REVIEW.mkdir(parents=True,exist_ok=True)
    # clear old review images/csv jsonl but keep directory
    for p in REVIEW.glob('quality_*.jpg'):
        try: p.unlink()
        except Exception: pass
    m=np.load(MODEL); w=m['w']; b=float(m['b'][0]); mu=m['mu']; sd=m['sd']
    allrows=[]
    for split in ['train','val','test']:
        for r in read_jsonl(DS/f'{split}.jsonl'):
            r=dict(r); r['split']=split; allrows.append(r)
    results=[]; hard=[]
    for r in allrows:
        x=(features(DS/r['image'])-mu)/sd; p=float(sigmoid(x@w+b)); pred='good' if p>=0.5 else 'bad'; conf=max(p,1-p); correct=(pred==r['label'])
        g,reason=grade(correct,conf)
        item={**r,'pred_label':pred,'prob_good':p,'confidence':conf,'quality_grade':g,'grade_reason':reason,'needs_human_review':False,'is_training_hard_case':g=='C','label_policy':'source label is ground truth'}
        (PRED/f"{r['image_id']}.pred.json").write_text(json.dumps(item,ensure_ascii=False,indent=2),encoding='utf-8')
        if item['is_training_hard_case']:
            hard.append(item); shutil.copy2(DS/r['image'], REVIEW/r['filename'])
        results.append(item)
    counts={g:sum(1 for x in results if x['quality_grade']==g) for g in ['A','B','C','D']}
    acc=sum(1 for x in results if x['pred_label']==x['label'])/len(results) if results else 0
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'label_policy':'source/manifest labels are ground truth; C means model error/training hard case','count':len(results),'accuracy_all_labeled':acc,'grade_counts':counts,'training_hard_case_count':len(hard),'predicted_dir':str(PRED),'hard_case_dir':str(REVIEW)}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
