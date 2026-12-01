"""Does a true middle frame increase the value of retaining its incoming action?"""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from protected_response import physical,predict


@torch.no_grad()
def run(task):
    ids,h,pre,cmd,real,follow,y,_=physical(task,set())
    m=model_for(task,cmd.shape[-1]//5).eval()
    n,k,d=real.shape
    past=h.repeat_interleave(k,0)
    first=torch.cat((pre.repeat_interleave(k,0),cmd.flatten(0,1)[:,None]),1)
    mid=predict(m,past,first).reshape_as(real)
    def read(state,lag):
        ctx=torch.cat((past[:,1:],state.reshape(n*k,1,d)),1)
        a=torch.cat((first[:,1:2],cmd.roll(lag,1).flatten(0,1)[:,None],follow.repeat_interleave(k,0)),1)
        return predict(m,ctx,a).reshape_as(y).double()
    t,p=read(real,0),read(mid,0)
    rt,rp=t-y,p-y
    reduce=lambda v:v.mean((1,2))
    data=[]
    for lag in range(1,k):
        dt,dp=read(real,lag)-t,read(mid,lag)-p
        vt=reduce((rt+dt).square()-rt.square())
        vp=reduce((rp+dp).square()-rp.square())
        residual=reduce((rt-rp)*(dt+dp))
        response=reduce((rt+rp+dt+dp)*(dt-dp))
        torch.testing.assert_close(vt-vp,residual+response)
        data.append(torch.stack((vt,vp,vt-vp,residual,response)))
    fields=torch.stack(data).mean(0).numpy()
    norm=reduce((y.double()-y.double().mean(1,keepdim=True)).square()).numpy()
    assert float(norm.sum())>0
    out={'ids':ids,'true_between_action_variance':norm.tolist(),'per_start':fields.tolist(),
         'pct_of_observed_action_variance':{key:ratios(100*v,norm) for key,v in
         zip(('observed','imagined','interaction','residual_term','response_term'),fields)}}
    (HERE/f'incoming-interaction-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['pct_of_observed_action_variance']['interaction'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
