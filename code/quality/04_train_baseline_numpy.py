#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageEnhance

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
DS=WF/'datasets'/'v1_seed'; MODEL=WF/'models'/'baseline_numpy_v2_label_truth.npz'; REPORT=WF/'reports'/'baseline_train_report.json'
IMG_SIZE=128; EPOCHS=1800; LR=0.04; L2=0.001

def read_jsonl(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def feature_from_image(im):
    im=ImageOps.exif_transpose(im).convert('RGB').resize((IMG_SIZE,IMG_SIZE))
    arr=np.asarray(im).astype(np.float32)/255.0
    mean=arr.mean(axis=(0,1)); std=arr.std(axis=(0,1))
    gray=np.asarray(im.convert('L')).astype(np.float32)/255.0
    bright=np.array([(gray<0.2).mean(),(gray>0.8).mean(),gray.mean(),gray.std()],dtype=np.float32)
    edges=np.asarray(im.convert('L').filter(ImageFilter.FIND_EDGES)).astype(np.float32)/255.0
    tex=np.array([edges.mean(), edges.std(), np.percentile(edges,90)],dtype=np.float32)
    hsv=np.asarray(im.convert('HSV')).astype(np.float32); h=hsv[:,:,0]/255.0; s=hsv[:,:,1]/255.0; v=hsv[:,:,2]/255.0
    hsvf=np.array([h.mean(),h.std(),s.mean(),s.std(),v.mean(),v.std(),(s>0.5).mean(),(v<0.35).mean()],dtype=np.float32)
    c=arr[40:88,40:88].mean(axis=(0,1)); diff=np.abs(c-mean)
    hist=[]
    for ch in range(3): hist.extend(np.histogram(arr[:,:,ch],bins=12,range=(0,1),density=True)[0].tolist())
    # coarse spatial color grid helps distinguish local rot/blemish from whole-image color.
    grid=[]
    for gy in range(4):
        for gx in range(4):
            patch=arr[gy*32:(gy+1)*32,gx*32:(gx+1)*32]
            grid.extend(patch.mean(axis=(0,1)).tolist())
            grid.append(float(np.asarray(patch.mean(axis=2)<0.25).mean()))
    return np.concatenate([mean,std,bright,tex,hsvf,diff,np.array(hist,dtype=np.float32),np.array(grid,dtype=np.float32)]).astype(np.float32)
def features(img_path, augment=False):
    im=Image.open(img_path)
    ims=[im]
    if augment:
        ims.append(ImageOps.mirror(im))
        ims.append(ImageEnhance.Brightness(im).enhance(0.9))
        ims.append(ImageEnhance.Brightness(im).enhance(1.1))
    return [feature_from_image(x) for x in ims]
def matrix(rows, augment=False):
    X=[]; y=[]
    for r in rows:
        for f in features(DS/r['image'], augment=augment):
            X.append(f); y.append(r['label_id'])
    return np.vstack(X), np.array(y,dtype=np.float32)
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-40,40)))
def eval_rows(rows,w,b,mu,sd):
    if not rows: return {'count':0,'accuracy':None,'good':0,'bad':0}
    X,y=matrix(rows,augment=False); X=(X-mu)/sd; p=sigmoid(X@w+b); pred=(p>=0.5).astype(np.float32)
    return {'count':int(len(y)),'accuracy':float((pred==y).mean()),'good':int(y.sum()),'bad':int((1-y).sum())}
def main():
    train=read_jsonl(DS/'train.jsonl'); val=read_jsonl(DS/'val.jsonl'); test=read_jsonl(DS/'test.jsonl')
    X,y=matrix(train,augment=True); mu=X.mean(axis=0); sd=X.std(axis=0)+1e-6; X=(X-mu)/sd
    w=np.zeros(X.shape[1],dtype=np.float32); b=0.0
    pos=max(y.sum(),1); neg=max(len(y)-y.sum(),1); weights=np.where(y>0, len(y)/(2*pos), len(y)/(2*neg)).astype(np.float32)
    losses=[]
    best=None
    for ep in range(EPOCHS):
        p=sigmoid(X@w+b); err=(p-y)*weights
        gw=X.T@err/len(y)+L2*w; gb=float(err.mean())
        w-=LR*gw; b-=LR*gb
        if ep in {0,99,299,599,1199,1799}:
            loss=float((-(y*np.log(p+1e-8)+(1-y)*np.log(1-p+1e-8))*weights).mean()+0.5*L2*np.sum(w*w)); losses.append([ep+1,loss])
    MODEL.parent.mkdir(parents=True,exist_ok=True); np.savez(MODEL,w=w,b=np.array([b]),mu=mu,sd=sd,feature_dim=np.array([len(w)]),label_truth=np.array(['manifest/source labels are ground truth']))
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'model':str(MODEL),'label_policy':'manifest/source labels are ground truth; prediction conflicts are model errors, not label challenges','losses':losses,'train':eval_rows(train,w,b,mu,sd),'val':eval_rows(val,w,b,mu,sd),'test':eval_rows(test,w,b,mu,sd),'note':'v2 uses label-truth policy, class weighting, light augmentation, and richer color/spatial features; still a small-data baseline.'}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
