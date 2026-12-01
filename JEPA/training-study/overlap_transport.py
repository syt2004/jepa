"""Use a separately measured physical tick to transport a coarse forecast residual in training."""
import json
import sys

import numpy as np
import torch

from action_gradient_transfer import summarize as reduction
from action_plane_summary import summarize as accuracy
from method_pilot import HERE,SEEDS
from overlap_phase import get_clips
from repair_shared_write import score
from trace_offset import test_sets


def local_velocity(z,action,bank):
    # Kernel inference of one recorded tick given current embedding and executed control.
    pos=z[bank,0].flatten(0,1).double()
    cmd=action[bank].flatten(0,1).double()
    vel=(z[bank,1]-z[bank,0]).flatten(0,1).double()
    ps=torch.pdist(pos).square().median().clamp_min(1e-10)
    cs=torch.pdist(cmd).square().median().clamp_min(1e-10)
    def kernel(x,u):
        dp=(x.double()[:,None]-pos).square().sum(-1)/ps
        du=(u.double()[:,None]-cmd).square().sum(-1)/cs
        return (-(dp+du)).exp()
    bias=vel.mean(0)
    gram=kernel(pos,cmd)
    gram.diagonal().add_(.1)
    weights=torch.linalg.solve(gram,vel-bias)
    return lambda x,u:(bias+kernel(x,u)@weights).to(x)


def run(task):
    tests=test_sets(task,set())
    model,z,a,ids,episodes,offsets,ticks=get_clips(task,tests,True)
    head=model.pred_proj.net[-1]
    orig=head.weight.clone()
    def predict(ix):
        hist=z[ix].flatten(0,1)
        cmd=a[ix].flatten(0,1)
        mid=model.predict(hist[:,:2],cmd[:,:2])[:,-1]
        q=model.predict(torch.cat((hist[:,:2],mid[:,None]),1),cmd)[:,-1]
        return mid.reshape(len(ix),2,-1),q.reshape(len(ix),2,-1)
    def mse(x):
        return x.double().square().flatten(1).mean(1)
    res={"groups":ids.tolist(),"raw_episodes":episodes.tolist(),"start":offsets.tolist(),
         "local_held":ids[72:].tolist(),"physical_held":{k:v[0] for k,v in tests.items()},"seeds":{}}
    held=torch.arange(72,96)
    stages={tag:{} for tag in tests}
    target=z[held,:,3]
    with torch.no_grad():
        _,base=predict(held)
    e=base-target
    observed=e[:,1]-e[:,0]
    zero=mse(observed)
    anchored_rows,stale_rows,direction_rows,vel_rows=[],[],[],[]
    for seed in SEEDS:
        order=torch.randperm(72,generator=torch.Generator().manual_seed(seed))
        # The teacher and forecast learner see entirely separate trajectory groups.
        bank,fit=order[:36],order[36:]
        v=local_velocity(z,ticks,bank)
        def change(end,model_p,cmd,stale=False,aligned=True):
            error=model_p-end
            ref=end.roll(1,0) if stale else end
            u=cmd if aligned else cmd.roll(1,0)
            return v(ref+error,u)-v(ref,u)
        with torch.no_grad():
            delta=change(target[:,0],base[:,0],ticks[held,3])
            stale=change(target[:,0],base[:,0],ticks[held,3],True)
            anchored_rows.append(mse(observed-delta))
            stale_rows.append(mse(observed-stale))
            direction_rows.append((observed*delta).sum(1))
            true_move=target[:,1]-target[:,0]
            vel_rows.append(mse(true_move-v(target[:,0],ticks[held,3])))
        head.weight.requires_grad_(True)
        mid,p=predict(fit)
        y=z[fit,:,3]
        residual=p-y
        phase=residual[:,1]-residual[:,0]
        basic=(mid-z[fit,:,2]).square().mean()+residual.square().mean()
        primary,=torch.autograd.grad(basic,head.weight,retain_graph=True)
        carry=change(y[:,0],p[:,0],ticks[fit,3])
        targets={"transport":phase-carry,"identity":phase,
                 "wrong_state":phase-change(y[:,0],p[:,0],ticks[fit,3],True),
                 "wrong_action":phase-change(y[:,0],p[:,0],ticks[fit,3],aligned=False),
                 "extra_terminal":residual}
        updates={"ordinary":primary}
        for name,target_error in targets.items():
            aux,=torch.autograd.grad(target_error.square().mean(),head.weight,retain_graph=True)
            updates[name]=primary+aux*(primary.norm()/aux.norm().clamp_min(1e-20))
        head.weight.requires_grad_(False)
        res["seeds"][str(seed)]={"teacher":ids[bank].tolist(),"learner":ids[fit].tolist()}
        for name,d in updates.items():
            head.weight.copy_(orig-.003*orig.norm()*d/d.norm())
            for tag,t in tests.items():
                stages[tag].setdefault(name,[]).append(score(model,t))
        head.weight.copy_(orig)
    anchored=torch.stack(anchored_rows).mean(0)
    stale=torch.stack(stale_rows).mean(0)
    v_err=torch.stack(vel_rows).mean(0)
    res["local"]={"transport_vs_identity":reduction(zero-anchored,zero),
                  "transport_vs_other_state":reduction(stale-anchored,stale),
                  "positive_inner":int((torch.stack(direction_rows).mean(0)>0).sum()),
                  "one_tick_vs_stationary":reduction(mse(true_move)-v_err,mse(true_move))}
    res["physical"]={}
    for tag,stage in stages.items():
        counts={name:[row[1] for row in rows] for name,rows in stage.items()}
        errs={name:torch.stack([row[0] for row in rows]).mean(0) for name,rows in stage.items()}
        res["physical"][tag]={k:{"accuracy":accuracy(counts,k)["transport"],
             "mse":reduction(errs[k]-errs["transport"],errs[k])} for k in counts if k!="transport"}
    (HERE/f"overlap-transport-{task}.json").write_text(json.dumps(res,allow_nan=False))
    print(task,res["local"],res["physical"]["natural"]["ordinary"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    for name in sys.argv[1:]:
        run(name)
