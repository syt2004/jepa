"""Out-of-episode prediction of the winner of two exactly middle-error-matched forecasts."""
import json
import sys

import numpy as np
import torch
from history_chord import direction, labels
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from protected_response import physical


@torch.no_grad()
def run(task):
    train=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([r[i] for r in train]) for i in (0,1))
    ids=np.concatenate([r[2] for r in train])
    nz,nu,ne=panel(task,HERE/f'fresh-{task}.npz')
    assert set(ne).isdisjoint(ids)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    def one(h,act,following,mid,y):
        p,axis,feat=direction(m,h,m.action_encoder(act))
        next_ac=m.action_encoder(torch.cat((act[:,1:],following[:,None]),1))
        def read(v):
            return m.predict(torch.cat((h[:,1:],v[:,None]),1),next_ac)[:,-1]
        alpha,delta,lo,hi=labels(read,p,axis,mid,y)
        return dict(geometry=feat,state=h[:,-1],motion=h[:,-1]-h[:,0],
                    axis=axis,actions=act.flatten(1),following=following,
                    middle=mid-p,gap=(lo-hi).double(),scale=(lo+hi).double(),
                    far=alpha,delta=delta)
    def ordinary(s,a):
        rows=[one(s[:,t:t+3],a[:,t:t+3],a[:,t+3],s[:,t+3],s[:,t+4]) for t in (0,1)]
        return {k:torch.stack([r[k] for r in rows],1).flatten(0,1) for k in rows[0]}
    training=ordinary(z,u)
    natural=ordinary(nz,nu)
    origins,h,prefix,branch,mid,follow,y,_=physical(task,set(ids))
    n,k=mid.shape[:2]
    act=torch.cat((prefix.repeat_interleave(k,0),branch.flatten(0,1)[:,None]),1)
    branches=one(h.repeat_interleave(k,0),act,follow[:,0].repeat_interleave(k,0),mid.flatten(0,1),y.flatten(0,1))
    test={'natural':(natural,len(ne)), 'physical':(branches,n)}
    out={'train':ids.tolist(),'test':{'natural':ne.tolist(),'physical':origins},'seeds':{}}
    for seed in SEEDS:
        rank=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        indices=(2*rank[:,None]+torch.arange(2)).flatten()
        fit,cal=indices[:160],indices[160:]
        configs={'history':['geometry','state','motion','axis','actions'],
                 'plan':['geometry','state','motion','axis','actions','following'],
                 'observed':['geometry','state','motion','axis','actions','following','middle']}
        def measure(pred,data,count):
            gap=data['gap']
            mean=lambda v:v.reshape(count,-1).mean(1).tolist()
            return dict(gain=mean(pred.sign()*gap),ideal=mean(gap.abs()),
                        accuracy=mean((1+pred.sign()*gap.sign())/2),energy=mean(data['scale']))
        models={}
        # Keep one shared population direction as the strongest zero-input hypothesis.
        blank=float(training['gap'][fit].mean().sign())
        models['constant']={name:measure(torch.full_like(v['gap'],blank),v,n) for name,(v,n) in test.items()}
        for mode,features in configs.items():
            matrices={}
            for col in features:
                ref=training[col][fit].double()
                base=torch.cdist(ref,ref).square()
                width=base[base>0].median().clamp_min(1e-12)
                matrices[col]={'fit':base/width,'cal':torch.cdist(training[col][cal].double(),ref).square()/width}
                matrices[col].update({name:torch.cdist(v[col].double(),ref).square()/width for name,(v,_) in test.items()})
            targets=training['gap'][fit]
            mean=targets.mean()
            best=float('-inf')
            for bw in (.25,1.,4.):
                kernel={key:torch.exp(-sum(matrices[col][key] for col in features)/(len(features)*bw)) for key in ('fit','cal',*test)}
                for ridge in (.01,.1,1.):
                    weight=torch.linalg.solve(kernel['fit']+ridge*torch.eye(len(fit)),targets-mean)
                    pred=kernel['cal']@weight+mean
                    score=float((pred.sign()*training['gap'][cal]).sum())
                    if score>best:
                        best=score
                        model={name:measure(kernel[name]@weight+mean,v,n) for name,(v,n) in test.items()}
            models[mode]=model
        out['seeds'][str(seed)]=models
    (HERE/f'history-choice-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
