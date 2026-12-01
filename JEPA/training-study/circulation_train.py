"""Fit a shared visual coordinate map and prediction head using three successive factual outcomes."""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from goal_log_odds import rollout
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from module import SIGReg
from ordinal_circulation import gaps,measure
from target_bisector import cost
from trace_offset import test_sets
from witness_switch import pair_metrics


def directed_target(p,y,mode):
    y=y.detach()
    e=p.detach()-y
    d=y.roll(1,1)-y.roll(-1,1)
    if mode=="foreign":
        d=d.roll(1,0)
    if mode=="independent":
        remove=(e*d).sum(-1,keepdim=True)*d/d.square().sum(-1,keepdim=True).clamp_min(1e-14)
    else:
        remove=(e*d).sum((1,2),keepdim=True)*d/d.square().sum((1,2),keepdim=True).clamp_min(1e-14)
    return remove


@torch.no_grad()
def score(m,T,test):
    _,h,prev,act,y,phys=test
    p=rollout(m,h@T,prev,act).double().numpy()
    y=(y@T).double().numpy()
    c=cost(p,y)
    # Signed sum of the three comparisons vanishes on true symmetric distances.
    g=gaps(c)
    return pair_metrics(c,phys),{"relative_circulation_energy":float((g.sum(-1)**2).sum()/max(1e-12,(g*g).sum())),
                                 "cycles":measure(c,phys)["cycles"]}


def run(task):
    chunks=[panel(task,ROOT/tag/task/"observations.npz") for tag in ("timing","prospective","replication")]
    z,u=[torch.cat([r[j] for r in chunks]) for j in (0,1)]
    ids=np.concatenate([r[2] for r in chunks])
    tests=test_sets(task,set(ids))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    head.requires_grad_(True)
    original={k:v.detach().clone() for k,v in head.state_dict().items()}
    eye=torch.eye(z.shape[-1])
    reg=SIGReg(num_proj=128)
    rows={k:{} for k in tests}
    pack={"test":{k:v[0] for k,v in tests.items()},"seeds":{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        fit=torch.randperm(len(ids),generator=gen)[:80]
        batches=[(fit[torch.randperm(len(fit),generator=gen)[:16]],torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(24)]
        pack["seeds"][str(seed)]={"fit":ids[fit].tolist(),"arms":{}}
        for mode in ("ordinary","cycle","foreign","independent"):
            head.load_state_dict(original)
            T=torch.nn.Parameter(eye.clone())
            opt=torch.optim.AdamW([{"params":[T],"lr":.0003,"weight_decay":0},
                                   {"params":head.parameters(),"lr":5e-5,"weight_decay":.001}])
            for j,(ix,t) in enumerate(batches):
                v=z[ix[:,None],t]@T
                a=m.action_encoder(u[ix[:,None],t[:,:3]])
                teacher=m.predict(v[:,:3],a)
                history=v[:,:1]
                for k in range(3):
                    pred=m.predict(history,a[:,:k+1])[:,-1:]
                    history=torch.cat((history,pred),1)
                p=history[:,1:]
                e=p-v[:,1:]
                torch.manual_seed(seed*97+j)
                loss=e.square().mean()+(teacher-v[:,1:]).square().mean()+.09*reg(v.transpose(0,1))
                if mode!="ordinary":
                    aux=directed_target(p,v[:,1:],mode)
                    # All auxiliary arms receive one quarter of the factual
                    # output-regression gradient norm, prior to sharing parameters.
                    scale=.25*e.detach().norm()/aux.norm().clamp_min(1e-9)
                    loss=loss+2*scale*((p-p.detach())*aux).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            info={}
            for tag,test in tests.items():
                rank,info[tag]=score(m,T.detach(),test)
                rows[tag].setdefault(mode,[]).append(rank)
            pack["seeds"][str(seed)]["arms"][mode]=info
        head.load_state_dict(original)
    pack["results"]={k:{other:summarize(r,other)["cycle"] for other in ("ordinary","foreign","independent")} for k,r in rows.items()}
    (HERE/f"circulation-train-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,pack["results"]["natural"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
