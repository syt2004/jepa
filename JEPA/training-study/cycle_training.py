"""Train away only the comparison deficits that survive all action-specific cost offsets."""
import json
import sys
import numpy as np
import torch
from choice_cycles import deficits,triples,measure
from fork_switch_fit import rollout,measures
from method_pilot import HERE,SEEDS,model_for
from witness_switch import train_data,evaluate
from trace_offset import test_sets


def view(task):
    if task=="logged":
        with np.load(HERE/"logged-forks-pusht.npz") as f:
            ids=f["groups"]
            init,end,act=[torch.from_numpy(f[k]) for k in ("start","end","actions")]
            dist,hashes=f["dist"],f["hashes"]
        m=model_for("pusht",2).eval().requires_grad_(False)
        starts=init[:,:1].expand_as(init)
        F,base=rollout(m,starts,act)
        held=np.random.default_rng(2112701).permutation(len(ids))
        def split(seed):
            return held[85:],held[60:85]
        def test():
            ix=held[:60]
            _,p=rollout(m,starts[ix],act[ix])
            c=(p.double()[:,:,None]-end[ix].double()[:,None]).square().mean(-1)
            return {"logged":dict(**measures(p,end[ix],dist[ix],hashes[ix]),
                                  cycles=measure(c,torch.from_numpy(dist[ix]).double()))}
        candidates,queries=triples(base.shape[1])
        return m,F,base,end,end,None,None,ids,split,test,{"logged":ids[held[:60]].tolist()},candidates,queries
    m,z,u,ids,H,F=train_data(task)
    base=m.pred_proj.net[-1](F)
    target=z[:,1:]
    teacher=m.pred_proj.net[-1](H)
    sets=test_sets(task,set(ids))
    panels={"follow":sets["natural"],**{"fork_"+k:v for k,v in sets.items()}}
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as v:
            panels["confirmation"]=(v["ids"].tolist(),*(torch.from_numpy(v[k]) for k in ("pre","prefix","branches","end")),v["dist"])
    candidates,queries=triples(base.shape[1])
    queries=torch.cat((torch.zeros((len(queries),1),dtype=torch.long),queries+1),1)
    def split(seed):
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed)).numpy()
        return order[:80],order[80:]
    return m,F,base,target,z,H,teacher,ids,split,lambda:evaluate(m,task,panels),{k:p[0] for k,p in panels.items()},candidates,queries


def run(task):
    with torch.no_grad():
        m,F,base,y,g,H,teacher,ids,split,test,groups,a,q=view(task)
        head=m.pred_proj.net[-1]
        old=head.weight.clone()
        truth=(y[:,:,None]-g[:,None]).square().mean(-1)
        cost=(base[:,:,None]-g[:,None]).square().mean(-1)
        pair,three,_=deficits(cost,truth,a,q,.5,False)
        out={"ids":groups,"geometry":{"total":pair.numel(),"pair":int((pair>1e-8).sum()),
                "three_exclusive":int(((pair<=1e-8)&(three>1e-8)).sum()),
                "three_stronger":int((three>pair+1e-8).sum())},"splits":{}}
    for seed in SEEDS:
        tr,cal=split(seed)
        gen=torch.Generator().manual_seed(seed+811)
        batches=[tr[torch.randperm(len(tr),generator=gen)[:16].numpy()] for _ in range(64)]
        row={"fit":ids[tr].tolist(),"cal":ids[cal].tolist(),"arms":{}}
        for mode in ("ordinary","cycle","pair","wrong","centered"):
            delta=torch.zeros_like(old,requires_grad=True)
            opt=torch.optim.AdamW([delta],lr=.0001,weight_decay=.001)
            for ix in batches:
                pred=base[ix]+F[ix]@delta.T
                r=pred-y[ix]
                loss=r.square().mean()
                if H is not None:
                    loss=loss+(teacher[ix]+H[ix]@delta.T-y[ix]).square().mean()
                if mode=="centered":
                    loss=loss+(r-r.mean(1,keepdim=True)).square().mean()
                elif mode!="ordinary":
                    c=(pred[:,:,None]-g[ix,None]).square().mean(-1)
                    truth_batch=truth[ix].roll(1,0) if mode=="wrong" else truth[ix]
                    two,three,_=deficits(c,truth_batch,a,q,.5,False)
                    loss=loss+(two if mode=="pair" else torch.maximum(two,three)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                move=F[cal]@delta.T
                scale=((move*(y[cal]-base[cal])).sum()/move.square().sum().clamp_min(1e-12)).clamp(0,1)
                head.weight.copy_(old+scale*delta)
                row["arms"][mode]=test()
                head.weight.copy_(old)
        out["splits"][str(seed)]=row
    (HERE/f"cycle-training-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
