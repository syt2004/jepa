"""Train on witnessed changes of goal preference along logged trajectories."""
import json
import sys
from itertools import combinations

import numpy as np
import torch
from action_moment import collect
from anchored_radius import branch
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from motion_train import choose
from trace_offset import test_sets


def windows(steps):
    # Forecasts correspond to image times 1..steps. Both queries are interior frames.
    return torch.tensor([(a,b,j,k) for a in range(steps) for b in range(a+3,steps)
                         for j,k in combinations(range(a+1,b),2)]).T


def gaps(p,z,index,ends=False):
    a,b,j,k=index
    goals=torch.stack((z[:,a if ends else j],z[:,b if ends else k]),2)
    def gap(x):
        return ((x[:,b,None]-goals).square()-(x[:,a,None]-goals).square()).mean(-1)
    return gap(p),gap(z)


def training_term(p,z,mode):
    z=z.detach()
    index=windows(z.shape[1])
    raw,true=gaps(p,z,index)
    if mode in ("repair","mirror","direction","shift","matched_hinge"):
        from switch_repair import repair_loss
        a,b,j,k=index
        return repair_loss(p[:,a],p[:,b],z[:,j],z[:,k],true,mode,True)
    eligible=true.prod(-1)<-1e-12
    if mode=="endpoints":
        raw,true=gaps(p,z,index,True)
    if mode=="clock":
        a,b,j,k=index
        phase=torch.stack((a+b-2*j,a+b-2*k),1).to(p)
        # A tied clock supplies no directional label.
        true=true.abs()*phase.sign()[None]
    # All timing controls see the same clips, mask, gradient units and margin rule.
    miss=(.5*true.abs()-raw*true.sign()).clamp_min(0)
    return (miss.amax(-1)*eligible).sum()/eligible.sum().clamp_min(1)


def pair_metrics(cost,physical):
    k=cost.shape[1]
    i,j,g,h=np.array([(i,j,g,h) for i,j in combinations(range(k),2)
                      for g,h in combinations([q for q in range(k) if q not in (i,j)],2)]).T
    def differences(v):
        return np.stack((v[:,j,g]-v[:,i,g],v[:,j,h]-v[:,i,h]),-1)
    d=differences(physical)
    m=differences(cost)
    eligible=(d[:,:,0]*d[:,:,1]<0)&(np.abs(d).min(-1)>.01)
    hit=(1+np.sign(d)*np.sign(m))/2
    both=hit.prod(-1)
    # Marginal fair ties; if both goals tie use independent random draws.
    lost=((1-hit)*np.abs(d)).mean(-1)
    selected,best=choose(cost,physical,True)
    return {"trials":eligible.sum(1).tolist(),"correct":(both*eligible).sum(1).tolist(),
            "loss":(lost*eligible).sum(1).tolist(),"regret":(selected-best).mean(1).tolist()}


def train_data(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    assert len(ids)==len(set(ids))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    a=m.action_encoder(u)
    seq=z[:,:1]
    hist,roll=[],[]
    for j in range(u.shape[1]):
        command=a[:,max(0,j-2):j+1]
        hist.append(collect(m,z[:,max(0,j-2):j+1],command))
        roll.append(collect(m,seq[:,-3:],command))
        seq=torch.cat((seq,m.pred_proj.net[-1](roll[-1].float())[:,None]),1)
    return m,z,u,ids,torch.stack(hist,1).float(),torch.stack(roll,1).float()


@torch.no_grad()
def evaluate(m,task,panels):
    result={}
    for name,v in panels.items():
        _,_,c,d,_,p,y,_=branch(m,task,v,name=="confirmation",name.startswith("fork_"))
        actual=(y[:,:,None]-y[:,None]).square().mean(-1).numpy()
        result[name]=pair_metrics(c.numpy(),d)
        result[name]["actual_images"]=pair_metrics(actual,d)["correct"]
    return result


def run(task,repair=False):
    with torch.no_grad():
        m,z,u,ids,H,F=train_data(task)
        head=m.pred_proj.net[-1]
        old=head.weight.clone()
        target=z[:,1:]
        native=head(F)
        base=head(H)
        panels=test_sets(task,set(ids))
        tests={"follow":panels["natural"],**{"fork_"+k:v for k,v in panels.items()}}
        if task=="cube":
            with np.load(HERE/"segment-validation-branches-cube.npz") as v:
                tests["confirmation"]=(v["ids"].tolist(),*(torch.from_numpy(v[k]) for k in ("pre","prefix","branches","end")),v["dist"])
        assert all(not set(v[0])&set(ids) for v in tests.values())
        i=windows(native.shape[1])
        pred,truth=gaps(native,target,i)
        a,b,j,k=i
        timing=torch.stack((a+b-2*j,a+b-2*k),1)
        keep=truth.prod(-1)<-1e-12
        def credit(margin):
            return ((1+margin.sign()*truth.sign())/2).prod(-1)
        count=lambda v:float((v*keep).sum())
        out={"ids":{k:v[0] for k,v in tests.items()},"geometry":{"possible":keep.numel(),"eligible":int(keep.sum()),
             "native":count(credit(pred)),"clock":count(credit(timing)),
             "non_clock_wrong_side":int(((timing[None]*truth<0).any(-1)&keep).sum())},
             "native":evaluate(m,task,tests),"splits":{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=gen)
        train,cal=order[:80],order[80:]
        batches=[train[torch.randperm(len(train),generator=gen)[:16]] for _ in range(64)]
        row={"fit":ids[train].tolist(),"cal":ids[cal].tolist(),"arms":{}}
        modes=("ordinary","repair","mirror","direction","shift","matched_hinge") if repair else ("ordinary","witness","clock","endpoints")
        for mode in modes:
            delta=torch.zeros_like(old,requires_grad=True)
            optimizer=torch.optim.AdamW([delta],lr=1e-4,weight_decay=.001)
            for ix in batches:
                now=native[ix]+F[ix]@delta.T
                loss=(now-target[ix]).square().mean()+(base[ix]+H[ix]@delta.T-target[ix]).square().mean()
                if mode!="ordinary":
                    loss=loss+training_term(now,target[ix],mode)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                move=F[cal]@delta.T
                alpha=(move*(target[cal]-native[cal])).sum()/move.square().sum().clamp_min(1e-12)
                head.weight.copy_(old+alpha.clamp(0,1)*delta)
                row["arms"][mode]=evaluate(m,task,tests)
                head.weight.copy_(old)
        out["splits"][str(seed)]=row
    stem="witness-repair" if repair else "witness-switch"
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1],"--repair" in sys.argv[2:])
