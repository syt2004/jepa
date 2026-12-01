"""Hold endpoints and action options fixed; vary the information preceding the fork."""
import json
import torch
from anchored_radius import branch
from joint_goal_oracle import measure
from method_pilot import HERE,model_for
from trace_offset import test_sets


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    out={}
    for task in ('reacher','pusht','cube','tworooms'):
        panels=test_sets(task,set())
        model=model_for(task,panels['natural'][3].shape[-1]//5).eval().requires_grad_(False)
        out[task]={}
        for name,panel in panels.items():
            _,h,pre,u,y,dist=panel
            n,k=u.shape[:2]
            assert h.shape[1]==3 and pre.shape[1]==2
            y=y.double()
            acts=torch.cat((pre.repeat_interleave(k,0),u.flatten(0,1)[:,None]),1)
            ac=model.action_encoder(acts)
            est=branch(model,task,panel,immediate=True)[5]
            observed=model.predict(h.repeat_interleave(k,0),ac)[:,-1].reshape_as(y).double()
            cold=model.predict(h[:,-1:].repeat_interleave(k,0),ac[:,-1:])[:,-1].reshape_as(y).double()
            out[task][name]={reader:measure(p,y,dist)['vs_matched'] for reader,p in
                             [('predicted',est),('observed',observed),('single',cold)]}
        print(task,flush=True)
    (HERE/'joint-goal-history.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
