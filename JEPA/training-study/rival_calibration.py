"""Do factual calibration errors cover the true cost of an unexecuted rival?"""
import json
import sys
from math import ceil

import numpy as np
import torch

from method_pilot import HERE,ROOT,model_for,panel


@torch.no_grad()
def study(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([v[i] for v in parts]) for i in (0,1))
    ids=np.concatenate([v[2] for v in parts])
    model=model_for(task,u.shape[-1]//5).eval()
    def predict(h,a):
        return torch.cat([model.predict(v,model.action_encoder(c))[:,-1] for v,c in zip(h.split(64),a.split(64))])
    def endpoints(pre,cmd):
        p=predict(pre[:,:2],cmd[:,:2])
        return predict(torch.cat((pre[:,:2],p[:,None]),1),cmd),predict(pre,cmd)
    # One window per independent calibration episode. No branch outcomes fitted.
    t=torch.arange(len(z))[:,None]%3+torch.arange(4)
    rows=torch.arange(len(z))[:,None]
    q,r=endpoints(z[rows,t[:,:3]],u[rows,t[:,:3]])
    y=z[rows,t][:,-1]
    out={'train':ids.tolist(),'panels':{}}
    stems=('aligned-natural','aligned-actions-primary') if task=='reacher' else ('choice-branches','shared-actions-primary')
    for s in stems:
        with np.load(HERE/f'{s}-{task}.npz') as f:
            pre,act,opts,goals=[torch.tensor(f[k]) for k in ('pre','prefix','branches','end')]
            groups,physical=f['ids'],f['dist']
        assert set(ids).isdisjoint(groups)
        n,k,d=goals.shape
        def cost(p,g):
            return torch.cdist(p.double(),g.double())/d**.5
        g=goals.flatten(0,1)
        c1,c2,cy=(cost(v,g) for v in (q,r,y))
        misses=torch.maximum(torch.minimum(c1,c2)-cy,cy-torch.maximum(c1,c2)).clamp_min(0)
        widths={a:misses.kthvalue(ceil((len(ids)+1)*a),dim=0).values.reshape(n,k).numpy()
                for a in (.5,.75,.9)}
        cmds=torch.cat((act.repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1)
        qp,rp=endpoints(pre.repeat_interleave(k,0),cmds)
        X,Y,Z=(cost(v.reshape_as(goals),goals).numpy() for v in (qp,rp,goals))
        lower,upper=np.minimum(X,Y),np.maximum(X,Y)
        result={}
        for name,width in [('raw',np.zeros((n,k))),('50',widths[.5]),('75',widths[.75]),('90',widths[.9]),('true',None)]:
            l,h=(Z,Z) if name=='true' else (lower-width[:,None],upper+width[:,None])
            stats={key:[np.zeros(n),np.zeros(n)] for key in ('coverage','changed','total','native','accept')}
            for a in range(k):
                for b in range(k):
                    if a==b:continue
                    gi=[v for v in range(k) if v not in (a,b)]
                    anchor=Z[:,a,gi]
                    low,high=l[:,b,gi],h[:,b,gi]
                    sign=np.sign((low+high)/2-anchor)
                    old=np.sign(X[:,b,gi]-X[:,a,gi])
                    outside=(anchor<low)|(anchor>high)
                    actual=physical[:,b,gi]-physical[:,a,gi]
                    valid=abs(actual)>.01
                    change=valid&outside&(sign!=old)
                    policy=np.where(outside,sign,old)
                    for key,sel,val in [
                        ('coverage',valid,(Z[:,b,gi]>=low)&(Z[:,b,gi]<=high)),('accept',valid,outside),
                        ('changed',change,(1+np.sign(actual)*sign)/2),
                        ('total',valid,(1+np.sign(actual)*policy)/2),('native',valid,(1+np.sign(actual)*old)/2)]:
                        stats[key][0]+=sel.sum(1)
                        stats[key][1]+=(sel*val).sum(1)
            result[name]={key:{'trials':a.tolist(),'correct':b.tolist()} for key,(a,b) in stats.items()}
        out['panels'][s]=dict(test=groups.tolist(),arms=result)
    (HERE/f'rival-calibration-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        study(task)
