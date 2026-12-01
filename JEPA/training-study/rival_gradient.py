"""Measure whether the new criterion supplies a nonzero or conflicting factual gradient."""
import json
import sys

import torch
from method_pilot import HERE,ROOT,model_for,panel
from rival_interval import training


def audit(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([v[j] for v in parts]) for j in (0,1))
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    out={}
    for label,states,cmds in [('train',z,u),('held',*panel(task,HERE/f'fresh-{task}.npz')[:2])]:
        order=torch.randperm(len(states),generator=torch.Generator().manual_seed(5529))
        arms={k:{q:[] for q in ('strength','base','cosine','active')} for k in ('interval','calibrated','point')}
        for ix in order.split(16):
            assert len(ix)==16
            for t in range(3):
                h=states[ix,t:t+2]
                y,actual=states[ix,t+3],states[ix,t+2]
                a=model.action_encoder(cmds[ix,t:t+3])
                p=model.predict(h,a[:,:2])[:,-1]
                q=model.predict(torch.cat((h,p[:,None]),1),a)[:,-1].detach().requires_grad_()
                base=torch.autograd.grad((q-y).square().mean(),q)[0]
                for mode,values in arms.items():
                    loss=training(model,h,a,p,actual,y,q,mode)
                    g=torch.autograd.grad(loss,q)[0]
                    for key,v in [('strength',g.norm(dim=1)),('base',base.norm(dim=1)),
                                  ('cosine',torch.nn.functional.cosine_similarity(g,base,dim=1,eps=1e-20)),
                                  ('active',g.norm(dim=1)>1e-14)]:
                        values[key].extend(v.tolist())
        out[label]=arms
    (HERE/f'rival-gradient-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    for t in sys.argv[1:]:
        audit(t)
