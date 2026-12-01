"""Fit a plane on 16 executed support actions. Rank eight other actions and goals."""
import json
import sys
import numpy as np
import torch

from action_frame_coordinates import run as simulate
from reachable_goal_plane import HERE,model_for,plane,project,equal_radius,score


@torch.inference_mode()
def run(task):
    ids,indices,h,pre,cmd,y,d=simulate(task,repeat=True,plane_experiment=True)
    m=model_for(task,pre.shape[-1]//5).eval().requires_grad_(False)
    n,k=y.shape[:2]
    assert k==24 and len(set(indices))==24
    mid=m.predict(h,m.action_encoder(pre))[:,-1:]
    ctx=torch.cat((h,mid),1).repeat_interleave(k,0)
    control=torch.cat((pre.repeat_interleave(k,0),cmd.repeat(n,1)[:,None]),1)
    p=m.predict(ctx,m.action_encoder(control))[:,-1].reshape_as(y).double()
    y=y.double()
    trg=y[:,16:]
    physical=d[:,16:,16:]
    out={'ids':ids,'indices':[int(v) for v in indices], 'arms':{'native':score(p[:,16:],trg,physical)}}
    for size in (2,4,8,16):
        o,v=plane(y[:,:size])
        point=project(p[:,16:],o,v)
        support=p[:,:size]
        radius=(support-project(support,o,v)).square().sum(-1).mean(1)[:,None,None].sqrt()
        out['arms'][f'project_{size}']=score(point,trg,physical)
        out['arms'][f'shell_{size}']=score(equal_radius(p[:,16:],point,radius),trg,physical)
        centered=trg-trg.mean(1,keepdim=True)
        out.setdefault('coverage',{})[str(size)]=[(centered@v.transpose(1,2)).square().sum((1,2)).tolist(),
                                                  centered.square().sum((1,2)).tolist()]
    o,v=plane(trg)
    out['arms']['all_test_goals']=score(project(p[:,16:],o,v),trg,physical)
    (HERE/f'goal-plane-new-commands-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,len(ids),'starts, 16 support and 8 test actions',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
