"""Evaluate certificates and negative controls, without consulting unverified costs for pruning."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from storage import CACHE

HERE=Path(__file__).resolve().parent


def projection(banks):
    pairs=[]
    for q in range(8):
        with np.load(banks/f'{q:02d}-00.npz') as b:
            pairs.append(b['pred'].astype(float)-b['goal'])
    arr=np.concatenate(pairs)
    _,v=np.linalg.eigh(arr.T@arr)
    return v[:,::-1].copy()


def evaluate(lower, full):
    shortlist=np.argsort(lower,kind='stable')[:30]
    threshold=full[shortlist].max()
    skip=lower>threshold+1e-8*max(1.,threshold)
    assert np.min(full-lower)>-1e-6
    exact=np.argsort(full,kind='stable')[:30]
    assert not skip[exact].any()
    return np.mean(skip)


def audit(task):
    banks=CACHE/task/'banks'
    v=projection(banks)
    rand=np.linalg.qr(np.random.default_rng(7371).normal(size=(192,192)))[0]
    records=[]
    for p in sorted(banks.glob('*.npz')):
        q,s=map(int,p.stem.split('-'))
        if q<8: continue
        with np.load(p) as f:
            delta=f['pred'].astype(float)-f['goal']
            start=f['start'].astype(float)-f['goal']
        full=(delta**2).sum(1)
        row=dict(query=q,round=s+1)
        for name,mat,dim in [('fixed',v,64),('random',rand,64),('small',v,32),('single',v,0)]:
            # The batch mean-action plan is item zero and is fully evaluated once.
            tail=delta@mat[:,dim:]
            coarse=(delta@mat[:,:dim])**2
            cheap=coarse.sum(1)
            row[name+'_projection']=evaluate(cheap,full)
            radial=np.linalg.norm(tail-tail[0],axis=1)
            sphere=cheap+(np.linalg.norm(tail[0])-radial)**2
            row[name+'_sphere']=evaluate(sphere,full)
            unit=tail[0]/max(1e-12,np.linalg.norm(tail[0]))
            row[name+'_direction']=evaluate(cheap+(tail@unit)**2,full)
            stale=start@mat[:,dim:]
            row[name+'_start_sphere']=evaluate(cheap+(np.linalg.norm(stale)-np.linalg.norm(tail-stale,axis=1))**2,full)
        records.append(row)
    with (HERE/task/'bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print(task,len(records),{k:round(np.mean([r[k] for r in records if r['query']<12]),3) for k in records[0] if k.startswith(('fixed','single'))})


if __name__=='__main__':
    audit(sys.argv[1])
