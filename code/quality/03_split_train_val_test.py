#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, random, time
from pathlib import Path

WF=Path(r'D:/date/contemporary file/fruit_quality_workflow')
DS=WF/'datasets'/'v1_seed'
ANN=DS/'annotations.jsonl'; REPORT=WF/'reports'/'split_dataset_report.json'
SEED=20260730

def read_jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def write_jsonl(p, rows):
    with p.open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')

def main():
    rows=read_jsonl(ANN)
    rng=random.Random(SEED)
    splits={'train':[],'val':[],'test':[]}
    for label in ['good','bad']:
        group=[r for r in rows if r['label']==label]
        rng.shuffle(group)
        n=len(group); n_train=max(1, round(n*0.7)) if n else 0; n_val=max(1, round(n*0.15)) if n>=3 else 0
        if n_train+n_val>n: n_val=max(0,n-n_train)
        splits['train']+=group[:n_train]
        splits['val']+=group[n_train:n_train+n_val]
        splits['test']+=group[n_train+n_val:]
    for k in splits: rng.shuffle(splits[k]); write_jsonl(DS/f'{k}.jsonl', splits[k])
    report={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'counts':{k:len(v) for k,v in splits.items()},'label_counts':{k:{lab:sum(1 for r in v if r['label']==lab) for lab in ['good','bad']} for k,v in splits.items()}}
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
