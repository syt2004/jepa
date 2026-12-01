"""At held-out real forks, reveal each part of the actual middle-state error separately."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from method_pilot import HERE,model_for
from protected_response import axes,physical,predict,project
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids,pre,prev,options,true,following,y,dist=physical(task,set())
    n,k,d=true.shape
    m=model_for(task,options.shape[-1]//5).eval().requires_grad_(False)
    history=pre[:,None].expand(n,k,3,d).flatten(0,1)
    u=torch.cat((prev[:,None].expand(n,k,2,-1),options[:,:,None]),2).flatten(0,1)
    nxt=torch.cat((u[:,1:],following.repeat_interleave(k,0)),1)
    mid=predict(m,history,u)
    real=true.flatten(0,1)
    err=real-mid
    basis,keep=axes(m,history,u)
    a=project(err,basis,keep)
    b=err-a
    common=torch.minimum(a.norm(dim=-1,keepdim=True),b.norm(dim=-1,keepdim=True))
    choices={'raw':mid,'true':real,'tangent':mid+a,'normal':mid+b,
             'equal_tangent':mid+F.normalize(a,dim=-1)*common,
             'equal_normal':mid+F.normalize(b,dim=-1)*common}
    out={'ids':ids,'scores':{}}
    for name,src in choices.items():
        pred=predict(m,torch.cat((history[:,1:],src[:,None]),1),nxt).reshape(n,k,d)
        c=(pred.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
        row=pair_metrics(c.numpy(),dist)
        row['mse']=(pred-y).square().mean((1,2)).tolist()
        row['contrast']=((pred-pred.mean(1,keepdim=True))-(y-y.mean(1,keepdim=True))).square().mean((1,2)).tolist()
        out['scores'][name]=row
    for name,v in [('tangent',a),('normal',b)]:
        step=.1*common*F.normalize(v,dim=-1)
        h1=torch.cat((history[:,1:],(mid+step)[:,None]),1)
        h2=torch.cat((history[:,1:],(mid-step)[:,None]),1)
        delta=(predict(m,h1,nxt)-predict(m,h2,nxt))/2
        out[name+'_gain']=(delta.square().sum(1)/step.square().sum(1).clamp_min(1e-12)).reshape(n,k).mean(1).tolist()
    (HERE/f'protected-oracle-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'oracle',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
