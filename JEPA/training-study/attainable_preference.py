"""Train the image ruler and dynamics against the physical preferences each can resolve."""
import json
import sys
from itertools import combinations

import numpy as np
import torch
from torch.nn.functional import linear
from action_moment import collect
from action_plane_summary import summarize
from goal_log_odds import rollout
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from task_units import FIELD,native,error_units
from trace_offset import test_sets
from witness_switch import pair_metrics


def make_rows(y,s,indices):
    a,b,g,sg=[],[],[],[]
    k=y.shape[1]
    for pos,ix in enumerate(indices.tolist()):
        peer=indices[(pos+1)%len(indices)].item()
        for i,j in combinations(range(k),2):
            for donor,goals in ((ix,[t for t in range(k) if t not in (i,j)]),(peer,range(k))):
                for t in goals:
                    a.append(k*ix+i); b.append(k*ix+j); g.append(k*donor+t)
                    sg.append([s[ix,i],s[ix,j],s[donor,t]])
    return torch.tensor(a),torch.tensor(b),torch.tensor(g),np.array(sg)


@torch.no_grad()
def measurements(model,tests,T):
    gram=T.T@T
    out={}
    for name,(_,h,prev,act,y,dist) in tests.items():
        p=rollout(model,h,prev,act)
        def rank(src,m):
            dif=src[:,:,None]-y[:,None]
            return pair_metrics(((dif@m)*dif).mean(-1).double().numpy(),dist)
        eye=torch.eye(len(T))
        out[name]={"joint":rank(p,gram),"images":rank(y,gram),"weights_only":rank(p,eye)}
    return out


def run(task):
    archive=ROOT/"timing"/task/"observations.npz"
    z,raw,ids=panel(task,archive)
    with np.load(archive) as data:
        n=len(ids)
        s=native(task,data[FIELD[task]][2*n:8*n]).reshape(n,6,-1)[:,2:]
    tests=test_sets(task,set(ids))
    model=model_for(task,raw.shape[-1]//5).requires_grad_(False).eval()
    head=model.pred_proj.net[-1]
    initial=head.weight.clone()
    eye=torch.eye(z.shape[-1])
    with torch.no_grad():
        a=model.action_encoder(raw)
        hist=z[:,:2]
        features=[]
        for j in range(1,5):
            f=collect(model,hist[:,-3:],a[:,max(0,j-2):j+1]).float()
            features.append(f)
            hist=torch.cat((hist,head(f)[:,None]),1)
        feat=torch.stack(features,1)
        y=z[:,2:]
    response={"train_pool":ids.tolist(),"held":{k:v[0] for k,v in tests.items()},"splits":{}}
    records={t:{} for t in tests}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(n,generator=gen)
        tr=order[:32]
        ii,jj,gg,states=make_rows(y,s,tr)
        raw_difference=error_units(task,states[:,1],states[:,2],local=True)-error_units(task,states[:,0],states[:,2],local=True)
        keep=torch.from_numpy(np.flatnonzero(np.abs(raw_difference)>.01))
        ii,jj,gg=ii[keep],jj[keep],gg[keep]
        sign=torch.from_numpy(np.sign(raw_difference[keep.numpy()])).float()
        flat_y=y.flatten(0,1)
        batches=[torch.randint(len(ii),(192,),generator=gen) for _ in range(36)]
        perms=[torch.randperm(192,generator=gen) for _ in batches]
        def margin(src,gold,idx):
            i,j,g=ii[idx],jj[idx],gg[idx]
            return sign[idx]*((src[j]-gold[g]).square().mean(1)-(src[i]-gold[g]).square().mean(1))
        full=torch.arange(len(ii))
        unit=margin(flat_y,flat_y,full).abs().median().clamp_min(1e-7)
        current_margin=margin(head(feat).flatten(0,1),flat_y,full)
        factual=margin(flat_y,flat_y,full)
        response["splits"][str(seed)]={"fit":ids[tr].tolist(),"comparisons":len(ii),
            "factual_correct":float((factual>0).float().mean()),"forecast_correct":float((current_margin>0).float().mean())}
        modes=("ordinary","both","attainable","shuffle","mean","equality","images_only")
        for mode in modes:
            weight=torch.nn.Parameter(initial.clone())
            transform=torch.nn.Parameter(eye.clone())
            opt=torch.optim.Adam([{"params":[weight],"lr":5e-5},{"params":[transform],"lr":.0005}])
            for batch,perm in zip(batches,perms):
                p=linear(feat,weight,head.bias)
                base=(p[tr]-y[tr]).square().mean()
                if mode!="ordinary":
                    gold=flat_y@transform.T
                    real=margin(gold,gold,batch)/unit
                    observed=(1-real).relu().mean()
                    # The camera ruler is trained on measured physical orders. Forecast
                    # comparisons update only the shared dynamics readout in this experiment.
                    frozen=transform.detach()
                    pred=margin(p.flatten(0,1)@frozen.T,flat_y@frozen.T,batch)/unit
                    budget=real.detach().clamp(max=1.)
                    if mode=="shuffle":
                        budget=budget[perm]
                    elif mode=="mean":
                        budget=budget.mean()
                    elif mode=="both":
                        budget=1.
                    temporal=(pred-real.detach()).abs().mean() if mode=="equality" else (budget-pred).relu().mean()
                    base=base+unit*observed
                    if mode!="images_only":
                        base=base+unit*temporal
                opt.zero_grad()
                base.backward()
                opt.step()
            head.weight.copy_(weight.detach())
            scored=measurements(model,tests,transform.detach())
            for tag,v in scored.items():
                for part,stats in v.items():
                    records[tag].setdefault(mode+"_"+part,[]).append(stats)
            head.weight.copy_(initial)
    response["panels"]={}
    for tag,stats in records.items():
        response["panels"][tag]={}
        for part in ("joint","images","weights_only"):
            chosen="attainable_"+part
            response["panels"][tag][part]={mode:summarize({chosen:stats[chosen],mode+"_"+part:stats[mode+"_"+part]},
                                                      mode+"_"+part)[chosen] for mode in modes if mode!="attainable"}
    (HERE/f"attainable-preference-{task}.json").write_text(json.dumps(response,allow_nan=False))
    print(task,response["panels"]["natural"]["joint"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task_name in sys.argv[1:]:
        run(task_name)
