"""Calibrate how far a backward check can safely move each forecast without a future frame."""
import json
import math
import sys

import numpy as np
import torch
from torch.nn import functional as F

from backcast_radius import backward_fit,rms
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from protected_response import physical,predict
from witness_switch import pair_metrics


def view(model,x,u):
    return dict(x=x[:,:3],a=u[:,:3],p=predict(model,x[:,:3],u[:,:3]),s=x[:,3],following=u[:,1:4],end=x[:,4])


def read(v,reader):
    R,T,b=reader
    src=v['x'][:,-1]
    a=v['a'][:,-1]
    c=a@T+b-src
    residual=v['p']@R+c
    true=v['s']@R+c
    old=src@R+v['a'][:,-2]@T+b-v['x'][:,-2]
    return_r=rms(residual)
    covars=torch.stack((return_r,rms(v['p']-src),rms(old),rms(src-v['x'][:,-2]),rms(a)),1)
    grad=residual@R.T
    slope=grad.norm(dim=1)/residual.norm(dim=1).clamp_min(1e-12)/src.shape[1]**.5
    return dict(feat=covars.double().clamp_min(1e-10).log(),actual=rms(true),
                radius=return_r,slope=slope,direction=F.normalize(grad,dim=1))


def calibrated_fit(features,targets,flat_indices):
    X=features[flat_indices]
    mu=X.mean(0)
    sd=X.std(0).clamp_min(.05)
    A=(X-mu)/sd
    y=targets[flat_indices].double().clamp_min(1e-10).log()
    W=torch.linalg.solve(A.T@A+.05*len(X)*torch.eye(X.shape[1]),A.T@(y-y.mean()))
    def scale(v):
        return (((v-mu)/sd)@W+y.mean()).clamp(-20,20).exp().float()
    return scale


def quantile(scores,miscoverage=.1):
    # Inputs to this operation are per-trajectory or per-reset nonconformity scores.
    rank=math.ceil((len(scores)+1)*(1-miscoverage))
    if rank>len(scores):
        return float('inf')
    return float(scores.sort().values[rank-1])


def shift(bound,geometry,p):
    length=(geometry['radius']-bound).clamp_min(0.)/geometry['slope'].clamp_min(1e-9)
    return p-length[:,None]*geometry['direction']


def diagnostics(v,g,bound,width):
    p=shift(bound,g,v['p'])
    e0=(v['p']-v['s']).square().sum(1)
    e=(p-v['s']).square().sum(1)
    change=(p-v['p']).square().sum(1)
    ok=g['actual']<=bound
    assert ((e+change-e0)[ok]<=2e-4*(1+e0[ok])).all()
    group=lambda q:q.reshape(-1,width).float().mean(1).tolist()
    return p,dict(coverage=group(ok),group_coverage=ok.reshape(-1,width).all(1).tolist(),
                  moved=group(change>1e-10),worse=group(e>e0+1e-6),mse=group(e/v['p'].shape[1]),
                  original=group(e0/v['p'].shape[1]))


def run(task):
    parts=[panel(task,ROOT/n/task/'observations.npz') for n in ('prospective','timing','replication')]
    z,u=(torch.cat([v[i] for v in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    def windows(z,u):
        return view(model,z.unfold(1,5,1).transpose(2,3).flatten(0,1),
                    u.unfold(1,4,1).transpose(2,3).flatten(0,1))
    train=windows(z,u)
    zz,uu,fresh_ids=panel(task,HERE/f'fresh-{task}.npz')
    assert set(ids).isdisjoint(fresh_ids)
    fresh=windows(zz,uu)
    groups,h,prefix,options,real,nxt,end,dist=physical(task,set(ids))
    n,k,d=real.shape
    history=h.repeat_interleave(k,0)
    menu=torch.cat((prefix.repeat_interleave(k,0),options.reshape(n*k,1,-1)),1)
    fol=torch.cat((menu[:,1:],nxt.repeat_interleave(k,0)),1)
    test=dict(x=history,a=menu,p=predict(model,history,menu),s=real.flatten(0,1),
              following=fol,end=end.flatten(0,1))
    def scores(p):
        y=predict(model,torch.cat((history[:,1:],p[:,None]),1),fol).reshape(n,k,d)
        result=pair_metrics((y.double()[:,:,None]-end.double()[:,None]).square().mean(-1).numpy(),dist)
        result['end_mse']=(y-end).square().mean((1,2)).tolist()
        return result
    pack=dict(train=ids.tolist(),fresh=fresh_ids.tolist(),test=groups,base=scores(test['p']),seeds={})
    for seed in SEEDS:
        fit,scale_ids,cal=np.split(np.random.default_rng(seed).permutation(len(ids)),[48,80])
        scale_ix,cal_ix=[(2*i[:,None]+np.arange(2)).flatten() for i in (scale_ids,cal)]
        R=backward_fit(z[fit],u[fit])
        row={}
        for reader_name,reader in [('backward',R),('identity',(torch.eye(d),torch.zeros(u.shape[-1],d),torch.zeros(d)))]:
            core,test_g,fresh_g=[read(v,reader) for v in (train,test,fresh)]
            scale=calibrated_fit(core['feat'],core['actual'],scale_ix)
            S=scale(core['feat'])
            ratios=(core['actual']/S)[cal_ix].reshape(-1,2).amax(1)
            q=quantile(ratios)
            raw_q=quantile(core['actual'][cal_ix].reshape(-1,2).amax(1))
            entry={}
            for mode in ('conditional','global','mean','true','zero','rescaled'):
                rs=[]
                for v,geom,width in [(test,test_g,k),(fresh,fresh_g,2)]:
                    pred_radius=scale(geom['feat'])
                    bound={'conditional':q*pred_radius,'global':torch.full_like(pred_radius,raw_q),
                           'mean':pred_radius,'true':geom['actual'],'zero':torch.zeros_like(pred_radius),
                           'rescaled':q*pred_radius.reshape(-1,width).roll(1,0).flatten()}[mode]
                    p,s=diagnostics(v,geom,bound,width)
                    if v is test:
                        s.update(scores(p))
                    rs.append(s)
                entry[mode]=dict(physical=rs[0],factual=rs[1])
            row[reader_name]=entry
        pack['seeds'][str(seed)]=row
    (HERE/f'backcast-certificate-{task}.json').write_text(json.dumps(pack,allow_nan=False),encoding='utf8')
    print(task,'certificate',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
