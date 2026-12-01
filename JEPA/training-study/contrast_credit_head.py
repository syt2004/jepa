"""Take one matched factual-output step on the deployed shared prediction head."""
import json
import sys

import numpy as np
import torch

from action_interaction import shared
from action_moment import collect
from bracket_actions import bracket
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from spatial_current import scoring


@torch.no_grad()
def run(task):
    tests={'eight':shared(task),'twelve':native_bank(task)}
    ids,z,u=training_data(task,set().union(*(set(v[0]) for v in tests.values())))
    rng=np.random.default_rng(4019)
    idx=rng.permutation(len(ids))
    train,cal=idx[16:],idx[:16]
    m=model_for(task,u.shape[-1]//5).eval()
    head=m.pred_proj.net[-1]
    weights,bias=head.weight.clone(),head.bias.clone()
    def make(subset):
        x=z[subset].unfold(1,4,1).transpose(2,3).flatten(0,1)
        actions=u[subset].unfold(1,3,1).transpose(2,3).flatten(0,1)
        a=m.action_encoder(actions)
        facts=torch.stack([collect(m,x[:,:j+1],a[:,:j+1]) for j in range(3)],1)
        choices=torch.cat((a[:,None,:1].expand(-1,3,-1,-1),a[:,:,None]),2)
        q=collect(m,x[:,:2].repeat_interleave(3,0),choices.flatten(0,1)).reshape_as(facts)
        unit=lambda v:torch.cat((v,torch.ones_like(v[:,:,:1])),2)
        return unit(facts),unit(q),(x[:,1:]-head(facts.float())).double()
    f,q,r=make(train)
    val,_,v=make(cal)
    ordinary=r.flatten(0,1).T@f.flatten(0,1)/(3*len(f))
    e=bracket(r)
    remove=e.T@bracket(f)/(4.5*len(f))
    send=e.T@bracket(q)/(4.5*len(f))
    wrong=e.roll(3,0).T@bracket(q)/(4.5*len(f))
    directions=dict(ordinary=ordinary,route=ordinary-remove+send,erase=ordinary-remove,
                    foreign=ordinary-remove+wrong,native=ordinary*0)
    result={}
    for mode,d in directions.items():
        size=(val@d.T).square().mean().sqrt()
        alpha=float(.1*v.square().mean().sqrt()/size) if size>0 else 0.
        head.weight.copy_(weights+alpha*d[:,:-1].float())
        head.bias.copy_(bias+alpha*d[:,-1].float())
        panel={}
        for tag,(held,h,prefix,options,y,metric) in tests.items():
            p=rollout(m,h,prefix,options).double()
            err=p-y
            centered=err-err.mean(1,keepdim=True)
            cost=(p[:,:,None]-y[:,None]).square().mean(-1)
            panel[tag]=dict(ids=held,effect=centered.square().sum((1,2)).tolist(),
                            score=scoring(cost.numpy(),metric))
        result[mode]=dict(alpha=alpha,panels=panel)
    head.weight.copy_(weights)
    head.bias.copy_(bias)
    (HERE/f'contrast-credit-head-{task}.json').write_text(json.dumps(dict(train=ids[train].tolist(),
                              calibration=ids[cal].tolist(),results=result),allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
