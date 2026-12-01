"""A controlled behavioral-policy shift on real transitions with a physically inert command tag."""
import json
import sys

import numpy as np
import torch

from feedback_credit import features,windows,fold_maps,correction
from method_pilot import HERE,ROOT,model_for,panel


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([x[i] for x in parts]) for i in (0,1))
    train=np.concatenate([x[2] for x in parts])
    model=model_for(task,u.shape[-1]//5).eval()
    def prepare(states,actions):
        flat=states.flatten(0,1)
        cmds=model.action_encoder(actions.flatten(0,1))
        def step(h,a):
            return torch.cat([model.predict(x,c)[:,-1] for x,c in zip(h.split(64),a.split(64))])
        p=step(flat[:,:2],cmds[:,:2])
        def read(middle):
            return step(torch.cat((flat[:,:2],middle[:,None]),1),cmds)
        return p,flat[:,2]-p,read
    wz,wu=windows(z,u)
    h,action=features(wz,wu)
    p,err,read=prepare(wz,wu)
    q=read(p)
    y=z[:,3:6].flatten(0,1)
    # Fit one axis on training episodes only. Its sign is irrelevant.
    direction=torch.linalg.svd(err.double()-err.double().mean(0),full_matrices=False).Vh[0]
    scores=err.double()@direction
    threshold=scores.median()
    tag=(scores>threshold).double().mul(2).sub(1)[:,None]
    def slope(v):
        return (v[tag[:,0]>0].mean(0)-v[tag[:,0]<0].mean(0))/2
    residual=y-q
    # Predict only the increment associated with the inert bit after adjusting
    # for past features AND the truly executed actions.
    maps=fold_maps(h+[action],tag,117,calibrate=True)
    d=correction(maps,err,model_residual=True)
    gap=read(p+d)-q
    intercept=residual.mean(0)
    betas={k:slope(t) for k,t in [('ordinary',residual),('adjusted',residual-gap),
                                    ('reverse',residual+gap),('wrong',residual-gap.roll(3,0))]}
    betas['ignore']=torch.zeros_like(intercept)
    def evaluate(zz,uu,yy):
        pm,e,reader=prepare(zz,uu)
        base=reader(pm)+intercept
        test_tag=((e.double()@direction)>threshold).float().mul(2).sub(1)[:,None]
        out={}
        truth=yy.flatten(0,1)
        for k,b in betas.items():
            factual=base+test_tag*b
            # Integrate both values of an independent fair bit exactly.
            rand=((base+b-truth).square()+(base-b-truth).square())*.5
            out[k]={'logged':(factual-truth).square().reshape_as(yy).mean((1,2)).tolist(),
                    'random':rand.reshape_as(yy).mean((1,2)).tolist(),
                    'energy':float(b.square().mean())}
        return out
    test,at,ids=panel(task,HERE/f'fresh-{task}.npz')
    assert set(ids).isdisjoint(train)
    held=evaluate(*windows(test,at),test[:,3:6])
    src='aligned-natural' if task=='reacher' else 'choice-branches'
    with np.load(HERE/f'{src}-{task}.npz') as f:
        pre,prev,opts,goals=[torch.from_numpy(f[k]) for k in ('pre','prefix','branches','end')]
        groups=f['ids'].tolist()
    assert set(groups).isdisjoint(train)
    n,k=opts.shape[:2]
    branch=evaluate(pre[:,None].expand(-1,k,-1,-1),torch.cat((prev[:,None].expand(-1,k,-1,-1),opts[:,:,None]),2),goals)
    out=dict(train=train.tolist(),test=ids.tolist(),fork=groups,flagged=float((tag>0).double().mean()),
             logged=held,branches=branch)
    (HERE/f'feedback-tag-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
