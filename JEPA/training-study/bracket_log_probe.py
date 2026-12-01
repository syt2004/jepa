"""Test whether averaging ordinary log labels can recover held-out finite action differences."""
import json
import sys

import numpy as np
import torch

from action_interaction import shared
from forecast_rotation import training_data
from method_pilot import HERE
from native_twelve_geometry import native_bank


def run(task):
    sets = {}
    for name, item in [('eight',shared(task)),('twelve',native_bank(task))]:
        ids,h,_,acts,y,_ = item
        sets[name] = (ids,h[:,1].double(),acts.double(),y.double())
    ids,z,u = training_data(task,set().union(*(set(t[0]) for t in sets.values())))
    z,u=z.double(),u.double()
    # The last visually observed state is one block before the common decision point,
    # matching the prefix available in the two held-out branch panels.
    h = torch.cat([z[:,t-2:t+1] for t in (2,3)])
    a = torch.cat([u[:,t-1:t+2] for t in (2,3)])
    v = torch.cat([z[:,t:t+3]-z[:,t-1:t+2] for t in (2,3)])
    hscale=torch.pdist(h.flatten(0,1)).square().median().clamp_min(1e-12)
    ascale=torch.pdist(a.flatten(0,1)).square().median().clamp_min(1e-12)
    def kernel(hx,ax,hy,ay):
        hx,hy,ax,ay = [q.flatten(0,1) for q in (hx,hy,ax,ay)]
        kh = torch.exp(-torch.cdist(hx,hy).square()/hscale)
        ku = ax@ay.T/ax.shape[-1]+torch.exp(-torch.cdist(ax,ay).square()/ascale)
        return kh+(1+kh)*ku
    ws = torch.tensor([-.5,1.,-.5],dtype=z.dtype)
    methods = {}
    for mode in ('factual','bracket','shuffle','temporal'):
        if mode=='factual':
            hx,ax,target=h.flatten(0,1)[:,None],a.flatten(0,1)[:,None],v.flatten(0,1)
            w=torch.ones(1,dtype=z.dtype)
        else:
            hx = h if mode=='temporal' else h[:,1:2].expand_as(h)
            ax,w=a,ws
            target=(v*w[None,:,None]).sum(1)
            if mode=='shuffle':
                target=target.roll(1,0)
        n,k=hx.shape[:2]
        gram=kernel(hx,ax,hx,ax).reshape(n,k,n,k)
        gram=torch.einsum('a,iajb,b->ij',w,gram,w)
        # Fixed regularization in units of mean kernel diagonal. Preserve the
        # zero-response solution when all actions in a bracket coincide.
        reg=.1*gram.diag().mean()
        coef=torch.linalg.solve(gram+reg*torch.eye(n,dtype=z.dtype),target)
        records={}
        for name,(held,h0,act,y) in sets.items():
            ng,kg=act.shape[:2]
            cross=kernel(h0[:,None].expand(-1,kg,-1),act,hx,ax).reshape(ng,kg,n,k)
            pred=torch.einsum('ijna,a,nd->ijd',cross,w,coef)
            p=pred-pred.mean(1,keepdim=True)
            truth=y-y.mean(1,keepdim=True)
            records[name]=dict(ids=held,error=(p-truth).square().sum((1,2)).tolist(),
                               signal=truth.square().sum((1,2)).tolist())
        methods[mode]=records
    result=dict(train=ids.tolist(),methods=methods)
    (HERE/f'bracket-log-probe-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,{m:{s:round(1-sum(r['error'])/sum(r['signal']),3) for s,r in d.items()}
                for m,d in methods.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
