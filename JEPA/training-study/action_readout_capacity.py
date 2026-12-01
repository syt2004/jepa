"""Measure independent action-feature motion in deployed heads, with an unrelated-span control."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from conditional_readout_pixels import augmented
from forecast_rotation import training_data
from method_pilot import HERE,model_for


@torch.no_grad()
def run(task):
    ids,z,u=training_data(task,set())
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    w=torch.cat((head.weight,head.bias[:,None]),1).double()
    records=[]
    for j in range(12):
        rng=torch.Generator().manual_seed(2969+971*j)
        idx=torch.randperm(len(ids),generator=rng)[:32]
        ts=torch.randint(3,(len(idx),1),generator=rng)+torch.arange(4)
        h=z[idx[:,None],ts]
        a=u[idx[:,None],ts[:,:3]]
        mid=m.predict(h[:,:2],m.action_encoder(a[:,:2]))[:,-1:]
        ctx=torch.cat((h[:,:2],mid),1)
        factual=augmented(collect(m,ctx,m.action_encoder(a)))
        alternate=a[:16].clone()
        alternate[:,2]=alternate[:,2].roll(1,0)
        fb=augmented(collect(m,ctx[:16],m.action_encoder(alternate)))
        fa=factual[:16]
        step=(h[:16,3].double()-fa@w.T).T@fa
        step/=step.norm()
        delta=fb-fa
        row={'ids':ids[idx].tolist(),'relative_action_change':float(delta.norm()/fb.norm())}
        for name,span in [('factual',fa),('unrelated',factual[16:])]:
            _,s,right=torch.linalg.svd(span,full_matrices=False)
            right=right[s>s.max()*1e-7]
            free=fb-(fb@right.T)@right
            remaining_delta=delta-(delta@right.T)@right
            row[name]=dict(relative_features=float(free.norm()/fb.norm()),
                           fraction_of_action_change=float(remaining_delta.norm()/delta.norm().clamp_min(1e-15)),
                           step_ceiling=float(torch.linalg.matrix_norm(free,ord=2)/(fa@step.T).norm()))
        records.append(row)
    (HERE/f'action-readout-capacity-{task}.json').write_text(json.dumps(records,allow_nan=False))
    print(task,{k:np.mean([v['factual'][k] for v in records]) for k in records[0]['factual']},flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
