"""Random dynamics, original held-out videos and native simulator branches, matched optimizer and batches."""
import json
import sys
import time

import numpy as np
import torch

from method_pilot import HERE, ROOT, panel
from choice_pixels import new_model
from transition_plans import rank


def choose(cost,distance,exclude_identity=False):
    costs=np.array(cost,copy=True)
    distances=np.array(distance,copy=True)
    if exclude_identity:
        diag=np.eye(costs.shape[-1],dtype=bool)[None]
        costs=np.where(diag,np.inf,costs)
        distances=np.where(diag,np.inf,distances)
    tied=costs==costs.min(axis=1,keepdims=True)
    # Uniform tie-breaking, including exact persistence at the start of training.
    return (distance*tied).sum(1)/tied.sum(1),distances.min(1)


@torch.no_grad()
def measure(m,branches,test,task):
    m.eval()
    z,control,actions,ends=[torch.from_numpy(branches[k]) for k in ("pre","prefix","branches","end")]
    ac=m.action_encoder(control)
    mid=m.predict(z[:,:2],ac)[:,-1]
    histories={"observed":z, "imagined":torch.cat([z[:,:2],mid[:,None]],1)}
    n,k=actions.shape[:2]
    cmds=torch.cat([ac[:,None].expand(n,k,2,-1),m.action_encoder(actions)[:,:,None]],2).flatten(0,1)
    def centered(x):
        return x-x.mean(1,keepdim=True)
    physical=branches["dist"]
    result={}
    for name,h in histories.items():
        h=h[:,None].expand(n,k,3,-1).flatten(0,1)
        pred=torch.cat([m.predict(x,a)[:,-1] for x,a in zip(h.split(48),cmds.split(48))]).reshape_as(ends).double()
        actual=ends.double()
        signal=centered(actual)
        response=centered(pred)
        loss=(response-signal).square().sum((1,2))
        cost=(pred[:,:,None]-actual[:,None]).square().mean(-1).numpy()
        taken,best=choose(cost,physical,True)
        result[name]={"effect_error":loss.tolist(),"effect_energy":signal.square().sum((1,2)).tolist(),
                      "response_energy":response.square().sum((1,2)).tolist(),
                      "cross":(response*signal).sum((1,2)).tolist(),
                      "regret":(taken-best).mean(1).tolist()}
    tz,tu,_=test
    state=tz[:,:1]
    a=m.action_encoder(tu)
    for j in range(5):
        nxt=m.predict(state[:,-3:],a[:,max(j-2,0):j+1])[:,-1:]
        state=torch.cat([state,nxt],1)
    result["mse"]=(state[:,1:]-tz[:,1:]).square().mean((1,2)).tolist()
    result["copy"]=(tz[:,:1]-tz[:,1:]).square().mean((1,2)).tolist()
    plans=rank(task,m.action_encoder,m.predict)
    phys=json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
    assert plans["groups"]==phys["groups"]
    cost=np.array(plans["cost"])
    for key in ("error","success"):
        result["plan_"+key]=choose(cost,np.array(phys[key]))[0].tolist()
    return result


def run(task,seed,steps,mode):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    test=panel(task,HERE/f"fresh-{task}.npz")
    with np.load(HERE/f"choice-branches-{task}.npz") as f:
        branches=dict(f)
    assert test[2].tolist()==branches["ids"].tolist() and not set(ids)&set(test[2])
    path=HERE/f"motion-{task}-{seed}-{steps}-{mode}.json"
    if path.exists():
        return
    torch.manual_seed(seed)
    variant=mode.removesuffix("_follow").removesuffix("_two").removesuffix("_shuffle")
    m=new_model(u.shape[-1],variant)
    del m.encoder, m.projector
    optimizer=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=5e-5,weight_decay=.001)
    sampling=torch.Generator().manual_seed(seed+315)
    pack={"train":ids.tolist(),"ids":test[2].tolist(),"seed":seed,"mode":mode,"steps":steps,"scores":{}}
    tick=time.perf_counter()
    for step in range(steps+1):
        if step in (0,1,16,48,steps):
            pack["scores"][str(step)]=measure(m,branches,test,task)
        if step==steps:
            break
        batch=torch.randperm(len(z),generator=sampling)[:16]
        t=torch.randint(3,(16,1),generator=sampling)+torch.arange(4)
        x=z[batch[:,None],t]
        raw=u[batch[:,None],t[:,:3]]
        if "_shuffle" in mode:
            raw=raw.roll(1,0)
        m.train()
        torch.manual_seed(seed*1009+step)
        control=m.action_encoder(raw)
        out=m.predict(x[:,:3],control)
        loss=(out-x[:,1:]).square().mean()
        if mode.removesuffix("_follow").endswith("_two"):
            ctx=torch.cat([x[:,:2],out[:,1:2]],1)
            loss=loss+(m.predict(ctx,control)[:,-1]-x[:,3]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        if step==0:
            gates=[p for k,p in m.predictor.named_parameters() if "adaLN_modulation" in k]
            gradnorm=lambda pars:sum(p.grad.detach().double().square().sum().item() for p in pars if p.grad is not None)**.5
            pack["initial"]={"copy_max":(out.detach()-x[:,:3]).abs().max().item(),
                             "gate_grad":gradnorm(gates),"readout_grad":gradnorm(m.pred_proj.parameters())}
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    if mode.endswith("_follow"):
        from motion_follow import follow_scores
        pack["follow"]=follow_scores(m,task)
    pack["seconds"]=time.perf_counter()-tick
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(pack,allow_nan=False))
    temp.replace(path)
    print(task,seed,mode,round(pack["seconds"],1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for mode in sys.argv[4:]:
        run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),mode)
