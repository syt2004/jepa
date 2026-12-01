"""Which immediate action differences survive one shared continuation?"""
import json
import sys
import numpy as np
import torch
from action_gradient_transfer import summarize as reduction
from action_moment import collect
from goal_log_odds import run as training
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from trace_offset import test_sets


def centered(x):
    return x-x.mean(1,keepdim=True)


def fit_map(x,y):
    x=x.flatten(0,1).double()
    y=y.flatten(0,1).double()
    gram=x.T@x
    gram.diagonal().add_(gram.diagonal().mean().clone())
    return torch.linalg.solve(gram,x.T@y)


def maps(model,z,u,seed):
    gen=torch.Generator().manual_seed(seed)
    shifts=[0]+(torch.randperm(len(z)-1,generator=gen)[:5]+1).tolist()
    b,k=len(z),len(shifts)
    last=torch.stack([u[:,2].roll(s,0) for s in shifts],1).flatten(0,1)
    prev=u[:,:2].repeat_interleave(k,0)
    raw=torch.cat((prev,last[:,None]),1)
    history=z[:,:3].repeat_interleave(k,0)
    def forecast(h,cmd):
        return model.pred_proj.net[-1](collect(model,h,model.action_encoder(cmd)).float())
    now=forecast(history,raw).reshape(b,k,-1)
    src=centered(now).double()
    real_suffix=u[:,3].repeat_interleave(k,0)
    def next_frame(states,previous_action,command):
        hist=torch.cat((history[:,1:],states.reshape(b*k,1,-1)),1)
        ctrl=torch.stack((prev[:,1],previous_action,command),1)
        return forecast(hist,ctrl).reshape_as(now)
    later=next_frame(now,last,real_suffix)
    only_state=next_frame(now,u[:,2].repeat_interleave(k,0),real_suffix)
    only_record=next_frame(now.mean(1,keepdim=True).expand_as(now),last,real_suffix)
    shuffled=next_frame(now,last,real_suffix.reshape(b,k,-1).roll(1,0).flatten(0,1))
    return {name:fit_map(src,centered(x)) for name,x in {
        "lasting":later,"state_only":only_state,"record_only":only_record,"immediate":now,
        "wrong_command":shuffled,"wrong_pair":later.roll(1,1)}.items()}


def metrics(model,z,u,seed):
    fitted=maps(model,z,u,seed)
    d=z.shape[-1]
    eye=torch.eye(d,dtype=torch.double)
    out={"native":eye}
    for name,a in fitted.items():
        m=a@a.T
        out[name]=.5*(eye+m*(d/m.trace().clamp_min(1e-20)))
    return out


@torch.no_grad()
def mechanism(task):
    parts=[panel(task,ROOT/k/task/"observations.npz") for k in ("prospective","timing","replication")]
    ids=np.concatenate([p[2] for p in parts])
    z,u=[torch.cat([p[i] for p in parts]) for i in (0,1)]
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    held,_,_,_,current,_=test_sets(task,set(ids))["natural"]
    name="aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{name}-{task}.npz") as f:
        np.testing.assert_array_equal(f["ids"],held)
        future=torch.from_numpy(f["end"]).double()
    x,y=centered(current.double()),centered(future)
    energy=lambda v:v.square().mean((1,2))
    losses={"identity":energy(x-y),"zero":energy(y)}
    records={}
    for seed in SEEDS:
        bank=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))[:56]
        for mode,a in maps(model,z[bank],u[bank],seed).items():
            records.setdefault(mode,[]).append(energy(x@a-y))
    losses.update({k:torch.stack(v).mean(0) for k,v in records.items()})
    return {"held":held,"vs":{k:reduction(v-losses["lasting"],v) for k,v in losses.items()},
            "future_over_current_energy":float(energy(y).sum()/energy(x).sum())}


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        training(task,metrics,"lasting-action-geometry","lasting")
        path=HERE/f"lasting-action-geometry-{task}.json"
        result=json.loads(path.read_text())
        result["mechanism"]=mechanism(task)
        path.write_text(json.dumps(result,allow_nan=False))
        print(task,result["mechanism"]["vs"]["identity"],flush=True)
