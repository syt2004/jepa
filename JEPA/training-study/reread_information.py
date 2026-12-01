"""Out-of-sample signed residual prediction with and without the source query responses."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE,ROOT,SEEDS,model_for
from visual_reread import last
from spatial_choice import score


@torch.no_grad()
def run(task):
    enc,action,ids,_=torch.load(HERE/f'visual-reread-encoding-{task}.pt',weights_only=False)
    views,observed=torch.load(HERE/f'visual-reread-held-{task}.pt',weights_only=False)
    groups,frame,commands,goal,dist=views['fork']
    assert not set(groups)&set(ids)
    with np.load(ROOT/'prospective'/task/'observations.npz') as f:
        m=model_for(task,len(f['sd'])).eval().requires_grad_(False)
    z=enc[:,:-2,:192].flatten(0,1)
    D=enc[:,:-2,192:].flatten(0,1)
    u=action[:,:-1].flatten(0,1)
    true=enc[:,1:-1,:192].flatten(0,1)
    final=enc[:,2:,:192].flatten(0,1)
    ac=m.action_encoder(action.unfold(1,2,1).transpose(2,3).flatten(0,1))
    p=last(m,z[:,None],ac[:,:1])
    n,k=commands.shape[:2]
    start=frame[:,:192]
    query_u=commands[:,0,0]
    test_p=last(m,start[:,None],m.action_encoder(query_u[:,None]))
    test_ac=m.action_encoder(commands.flatten(0,1))
    test_z=start.repeat_interleave(k,0)
    def test(delta):
        mid=test_p+delta.float()
        y=last(m,torch.stack((test_z,mid.repeat_interleave(k,0)),1),test_ac).reshape(n,k,-1)
        real=goal[:,:,:192]
        out=score(y,real,dist,'fork')
        out['mse']=(y-real).square().mean((1,2)).tolist()
        out['middle']=(mid-observed).square().mean(1).tolist()
        return out
    out=dict(groups=groups,native=test(torch.zeros_like(test_p)),seeds={})
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(len(ids))
        fit,cal=[(4*t[:,None]+np.arange(4)).flatten() for t in (order[:48],order[48:])]
        def distance(train,query):
            x=train[fit].double()
            d=torch.cdist(torch.cat((train[cal],query)).double(),x).square()
            self_dist=torch.cdist(x,x).square()
            unit=self_dist.triu(1)[self_dist.triu(1)>0].median().clamp_min(1e-12)
            return self_dist/unit,d/unit
        da=distance(u,query_u)
        dz=distance(z,start)
        dp=distance(p-z,test_p-start)
        dv=distance(D,frame[:,192:])
        residual=(true-p)[fit].double()
        def training_score(delta):
            mid=p[cal]+delta.float()
            y=last(m,torch.stack((z[cal],mid),1),ac[cal])
            return float((mid-true[cal]).square().mean()+(y-final[cal]).square().mean())
        row={}
        for style in ('pooled','image','foreign'):
            vv=dv
            if style=='foreign':
                perm=np.roll(np.arange(len(fit)),4)
                perm2=np.r_[np.roll(np.arange(len(cal)),4),len(cal)+np.roll(np.arange(n),1)]
                vv=(dv[0][perm][:,perm],dv[1][perm2][:,perm])
            options=[(training_score(torch.zeros_like(p[cal])),0.,0.,0.,torch.zeros_like(test_p))]
            for width in (.25,1.,4.):
                base=[torch.exp(-width*(a+b+c)/3) for a,b,c in zip(da,dz,dp)]
                # The base choice is available in every arm. All arms share the same
                # response target, intercept, regularizers and held-out loss.
                for weight in ((0.,) if style=='pooled' else (0.,.5,1.)):
                    K,C=[b*((1-weight)+weight*torch.exp(-width*v)) for b,v in zip(base,vv)]
                    eig,Q=torch.linalg.eigh((K+K.T)/2)
                    rhs=Q.T@(residual-residual.mean(0))
                    for lam in (.01,.1,1.,10.):
                        delta=(C@Q)@(rhs/(eig[:,None].clamp_min(0)+lam))+residual.mean(0)
                        options.append((training_score(delta[:len(cal)]),width,weight,lam,delta[len(cal):]))
            loss,width,weight,lam,delta=min(options,key=lambda x:x[0])
            row[style]=dict(cal=loss,width=width,weight=weight,lam=lam,test=test(delta))
        out['seeds'][str(seed)]=row
    (HERE/f'reread-information-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'conditional mean',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
