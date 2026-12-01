"""Factorial decomposition of the same actuator rotation at its two temporal uses."""
import json
import sys

import torch

from action_calibration_paths import apply_map,rotation
from method_pilot import HERE,model_for
from prefix_news_probe import ratios
from protected_response import physical


@torch.no_grad()
def run(task):
    ids,h,pre,commands,_,follow,goal,_=physical(task,set())
    n,k=commands.shape[:2]
    d=commands.shape[-1]//5
    model=model_for(task,d).eval()
    history=h[:,1:3].repeat_interleave(k,0)
    old=model.action_encoder(pre[:,-1:]).repeat_interleave(k,0)
    last=model.action_encoder(follow).repeat_interleave(k,0)
    commands=commands.flatten(0,1)[:,None]
    result={'ids':ids,'angles':{}}
    for angle in (-30,30):
        exact=model.action_encoder(commands)
        wrong=model.action_encoder(apply_map(commands,rotation(d,angle)))
        p={}
        for i,a in enumerate((exact,wrong)):
            middle=model.predict(history,torch.cat((old,a),1))[:,-1:]
            ctx=torch.cat((history,middle),1)
            for j,b in enumerate((exact,wrong)):
                p[i,j]=model.predict(ctx,torch.cat((old,b,last),1))[:,-1].reshape_as(goal).double()
        mediated=.5*(p[1,0]-p[0,0]+p[1,1]-p[0,1])
        direct=.5*(p[0,1]-p[0,0]+p[1,1]-p[1,0])
        diff=p[1,1]-p[0,0]
        torch.testing.assert_close(mediated+direct,diff)
        avg=lambda v:v.mean((1,2)).numpy()
        cross=avg(2*mediated*direct)
        scale=avg(mediated.square()+direct.square())
        torch.testing.assert_close(diff.square().mean((1,2)),torch.from_numpy(scale+cross))
        def err(key):
            return avg((p[key]-goal).square())
        denominator=avg((goal.double()-goal.double().mean(1,keepdim=True)).square())
        result['angles'][angle]={'interference_pct':ratios(100*cross,scale),
            'mediated_energy_pct':ratios(100*avg(mediated.square()),scale),
            'joint_rotation_damage_pct_of_action_signal':ratios(100*(err((1,1))-err((0,0))),denominator),
            'fix_replay_alone_pct_of_action_signal':ratios(100*(err((1,1))-err((1,0))),denominator),
            'fix_mediated_alone_pct_of_action_signal':ratios(100*(err((1,1))-err((0,1))),denominator)}
    (HERE/f'action-calibration-interaction-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,result['angles'][30],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
