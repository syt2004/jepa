"""Quantify exact elite screening on the released LeWM scoring model and CEM update."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from storage import ROOT
REPO = ROOT/'le-wm'
sys.path.insert(0,str(REPO))
from local_cpu import load_model, DATA
from module import Embedder
from PIL import Image
from storage import CACHE


def checkpoint(task):
    if task=='pusht': folder=DATA
    elif task=='reacher': folder=ROOT/'variance-study/reacher'
    else: folder=HERE/task
    config=json.loads((folder/'config.json').read_text())
    # Use the official construction for Push-T, replacing only the action input for Cube.
    m=load_model(DATA/'weights.pt')
    m.action_encoder=Embedder(**{k:v for k,v in config['action_encoder'].items() if k!='_target_'})
    weights=folder/'weights.pt'
    if not weights.exists(): weights=CACHE/task/'weights.pt'
    m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    return m.eval(), config['action_encoder']['input_dim']


def screen(delta, basis):
    exact=np.square(delta).sum(1)
    lower=np.square(delta@basis).sum(1)
    shortlist=np.argsort(lower,kind='stable')[:30]
    threshold=exact[shortlist].max()
    skipped=lower>threshold+1e-9*max(1.,threshold)
    elite=np.argsort(exact,kind='stable')[:30]
    assert not skipped[elite].any()
    return [int(skipped.sum()),len(set(elite)&set(shortlist))]


@torch.inference_mode()
def run(task, threads, archive):
    torch.set_num_threads(threads)
    model,action_dim=checkpoint(task)
    directory=HERE/task
    pairs=np.load(directory/'pairs.npz')['pixels']
    px=torch.tensor(pairs).permute(0,1,4,2,3).float()/255
    px=(px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
    y=torch.cat([model.encode({'pixels':p})['emb'] for p in px.split(4)])
    random_basis=np.linalg.qr(np.random.default_rng(6117).normal(size=(192,192)))[0]
    training,rows=[],[]
    for q in range(32):
        # Calibrate a fixed rotation using only early-round residuals on the first 8 goals.
        if q==8:
            arr=np.concatenate(training)
            _,vec=np.linalg.eigh(arr.T@arr)
            basis=vec[:,::-1].copy()
        generator=torch.Generator().manual_seed(9811+q)
        mean=torch.zeros(1,5,action_dim); sd=torch.ones_like(mean)
        for step in range(30 if 8<=q<12 else (8 if archive and q<8 else 1)):
            acts=torch.randn((300,5,action_dim),generator=generator)*sd+mean
            acts[0]=mean[0]
            tm=time.perf_counter()
            p=px[q,0][None,None,None].expand(1,300,1,-1,-1,-1)
            cache=CACHE/task/'banks'/f'{q:02d}-{step:02d}.npz'
            pred=None
            if archive and cache.exists():
                try:
                    with np.load(cache) as previous:
                        if np.array_equal(previous['acts'],acts.numpy()):
                            pred=torch.from_numpy(previous['pred'])
                            secs=float(previous['seconds'])
                except (OSError,EOFError,KeyError,ValueError):
                    pred=None
            if pred is None:
                pred=model.rollout({'pixels':p},acts[None])['predicted_emb'][0,:,-1]
                secs=time.perf_counter()-tm
            delta=(pred-y[q,1]).double().numpy()
            full=(pred-y[q,1]).square().sum(-1)
            elite=acts[torch.topk(full,30,largest=False).indices]
            mean,sd=elite.mean(0,keepdim=True),elite.std(0,keepdim=True)
            if archive:
                banks=CACHE/task/'banks'
                banks.mkdir(exist_ok=True,parents=True)
                tmp=banks/f'{q:02d}-{step:02d}.new.npz'
                np.savez(tmp, pred=pred.numpy(), acts=acts.numpy(),
                         goal=y[q,1].numpy(), start=y[q,0].numpy(), seconds=secs)
                os.replace(tmp,banks/f'{q:02d}-{step:02d}.npz')
            if q<8:
                if step==0: training.append(delta)
                continue
            row=dict(query=q,step=step+1,seconds=secs)
            for d in [32,64,96]:
                row[str(d)]=screen(delta,basis[:,:d])
                row['random'+str(d)]=screen(delta,random_basis[:,:d])
            rows.append(row)
        print(task,'query',q,flush=True)
        if q>=8:
            tmp=directory/'result.tmp'
            tmp.write_text(json.dumps(rows))
            os.replace(tmp,directory/'result.json')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--archive',action='store_true')
    args=parser.parse_args()
    run(args.task,args.threads,args.archive)
