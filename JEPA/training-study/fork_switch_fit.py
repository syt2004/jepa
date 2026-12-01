"""Train the two sides of a witnessed action reversal on real equal-horizon PushT logs."""
import json
import sys
from itertools import combinations

import numpy as np
import torch
from action_moment import collect
from method_pilot import HERE,SEEDS,model_for
from motion_train import choose
from witness_switch import pair_metrics


def indices(k):
    return torch.tensor([(i,j,g,h) for i,j in combinations(range(k),2)
                         for g,h in combinations([x for x in range(k) if x not in (i,j)],2)]).T


def split_gaps(cost,index):
    i,j,g,h=index
    return torch.stack((cost[:,j,g]-cost[:,i,g],cost[:,j,h]-cost[:,i,h]),-1)


def switch_loss(pred,goals,dist,mode,index):
    # Each pair of queries is independent of the two candidate endpoints.
    cost=(pred[:,:,None]-goals[:,None]).square().mean(-1)
    target=(goals[:,:,None]-goals[:,None]).square().mean(-1)
    true=split_gaps(target,index)
    if mode in ("repair","mirror","matched_hinge"):
        from switch_repair import repair_loss
        i,j,g,h=index
        return repair_loss(pred[:,i],pred[:,j],goals[:,g],goals[:,h],true,mode,True)
    gap=split_gaps(cost,index)
    strength=true.abs().min(-1).values.detach()
    signs=true.sign()
    if mode=="physical":
        # Privileged comparison: read only signs from the archived physical states.
        physical=split_gaps(dist,index)
        signs=physical.sign()
        good=(signs.prod(-1)<0)&(physical.abs().min(-1).values>.01)
    else:
        good=signs.prod(-1)<0
    if mode=="shuffled":
        # Exchange orientation labels across origins, keeping the same eligible
        # quadruples and target gap magnitude. Force the signs to be opposite.
        left=signs[:,:,0].roll(1,0)
        signs=torch.stack((left,-left),-1)
    margin=.5*strength
    oriented=signs*gap
    if mode=="separate":
        loss=(margin[:,:,None]-oriented).clamp_min(0).mean(-1)
    elif mode=="slope":
        loss=(margin-oriented.mean(-1)).clamp_min(0)
    else:
        loss=(margin-oriented.min(-1).values).clamp_min(0)
    return (loss*good).sum()/good.sum().clamp_min(1)


def rollout(m,start,actions):
    n,k=start.shape[:2]
    u=m.action_encoder(actions.flatten(0,1))
    h=start.reshape(n*k,1,-1)
    for j in range(u.shape[1]):
        feat=collect(m,h[:,-3:],u[:,max(0,j-2):j+1]).float()
        state=m.pred_proj.net[-1](feat)
        h=torch.cat((h,state[:,None]),1)
    return feat.reshape(n,k,-1),state.reshape(n,k,-1)


def measures(p,y,d,hashes):
    cost=(p.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
    result=pair_metrics(cost,d)
    k=cost.shape[1]
    ix=indices(k)
    truth=split_gaps(torch.from_numpy(d),ix)
    select=(truth.prod(-1)<0)&(truth.abs().min(-1).values>.01)
    pred=split_gaps(torch.from_numpy(cost),ix)
    both=((1+pred.sign()*truth.sign())/2).prod(-1)
    ids=ix.numpy()
    exact=np.all(hashes[:,ids.T]==hashes[:,ids[0],None],axis=-1)
    valid=select&torch.from_numpy(exact)
    result["exact_trials"]=valid.sum(1).tolist()
    result["exact_correct"]=(both*valid).sum(1).tolist()
    return result


@torch.no_grad()
def run(terminal=False):
    with np.load(HERE/"logged-forks-pusht.npz") as f:
        start,end,actions=[torch.from_numpy(f[k]) for k in ("start","end","actions")]
        d=f["dist"].astype("float64")
        groups=f["groups"]
        hashes=f["hashes"]
    assert len(groups)==len(set(groups))
    rng=np.random.default_rng(2112701)
    perm=rng.permutation(len(groups))
    hold,cal,fit=perm[:60],perm[60:85],perm[85:]
    assert len(fit)>=70
    m=model_for("pusht",2).eval().requires_grad_(False)
    old=m.pred_proj.net[-1].weight.clone()
    shared=start[:,:1].expand_as(start)
    features,p=rollout(m,shared,actions)
    index=indices(start.shape[1])
    dist=torch.from_numpy(d).float()
    def score():
        _,out=rollout(m,shared[hold],actions[hold])
        return measures(out,end[hold],d[hold],hashes[hold])
    observed=measures(end[hold],end[hold],d[hold],hashes[hold])
    _,own=rollout(m,start[hold],actions[hold])
    out={"groups":{k:groups[v].tolist() for k,v in (("fit",fit),("cal",cal),("test",hold))},
         "all_equal_start_images":int((hashes==hashes[:,:1]).all(1).sum()),
         "true_images":observed,"own_image":measures(own,end[hold],d[hold],hashes[hold]),
         "base":score(),"runs":{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        batches=[fit[torch.randperm(len(fit),generator=gen)[:12].numpy()] for _ in range(96)]
        row={}
        modes=("ordinary","repair","mirror","matched_hinge") if terminal else ("ordinary","repair","mirror","matched_hinge","coupled","separate","slope","shuffled","physical")
        for mode in modes:
            delta=torch.zeros_like(old,requires_grad=True)
            optimizer=torch.optim.AdamW([delta],lr=.0001,weight_decay=.001)
            with torch.enable_grad():
                for ix in batches:
                    pred=p[ix]+features[ix]@delta.T
                    loss=(pred-end[ix]).square().mean()
                    if mode!="ordinary":
                        loss=loss+switch_loss(pred,end[ix],dist[ix],mode,index)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            correction=features[cal]@delta.T
            scale=((correction*(end[cal]-p[cal])).sum()/correction.square().sum().clamp_min(1e-10)).clamp(0,1)
            m.pred_proj.net[-1].weight.copy_(old+scale*delta)
            row[mode]=score()
            row[mode]["scale"]=float(scale)
            if terminal:
                single=p[hold]+scale*(features[hold]@delta.T)
                row[mode]["last_only"]=measures(single,end[hold],d[hold],hashes[hold])
            m.pred_proj.net[-1].weight.copy_(old)
        out["runs"][str(seed)]=row
    name="fork-switch-terminal-pusht.json" if terminal else "fork-switch-fit-pusht.json"
    (HERE/name).write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run("--last-only" in sys.argv)
