"""Physical-state readout and trajectory-chord geometry using separate recorded episodes."""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from goal_log_odds import cost,rollout
from method_pilot import HERE,ROOT,model_for,panel
from task_units import FIELD,decode_state,encode_state,error_units,native
from trace_offset import test_sets
from witness_switch import pair_metrics


def training_pairs(task):
    all_z,all_s,all_ids=[],[],[]
    for tag in ("prospective","timing","replication"):
        path=ROOT/tag/task/"observations.npz"
        xs,_,ids=panel(task,path)
        with np.load(path) as data:
            n=len(ids)
            if tag=="timing":
                zs=xs
                state=data[FIELD[task]][2*n:8*n]
            else:
                zs=xs[:,[0,-1]]
                state=data[FIELD[task]][:2*n]
            state=native(task,state)
            if task=="pusht":
                state=state.copy()
                state[:,:4]/=20.
                # Match native task scaling of the orientation locally.
            truth=encode_state(task,state)
            if task=="pusht":
                truth[:,4:]/=np.pi/9
            all_z.append(zs.double())
            all_s.append(torch.from_numpy(truth).double().reshape(n,zs.shape[1],-1))
            all_ids.extend(ids.tolist())
    assert len(set(all_ids))==len(all_ids)
    return all_z,all_s,all_ids


def make_reader(x,y):
    mx,my=x.mean(0),y.mean(0)
    x0,y0=x-mx,y-my
    gram=x0@x0.T
    ridge=.01*gram.diagonal().mean()
    linear=x0.T @ torch.linalg.solve(gram+ridge*torch.eye(len(x)),y0)
    scale=torch.pdist(x).square().median().clamp_min(1e-12)
    k=(-torch.cdist(x,x).square()/scale).exp()
    alpha=torch.linalg.solve(k+.01*torch.eye(len(x)),y0)
    def apply(v,nonlinear):
        flat=v.double().flatten(0,1)
        estimate=my+((-torch.cdist(flat,x).square()/scale).exp()@alpha if nonlinear else (flat-mx)@linear)
        return estimate.reshape(*v.shape[:2],-1)
    return apply


def physical_cost(task,s,t):
    def decode(v):
        x=v.numpy().copy()
        if task=="pusht":
            x[...,:4]*=20.
            x[...,4:]*=np.pi/9
        return decode_state(task,x)
    s,t=decode(s),decode(t)
    return error_units(task,s[:,:,None],t[:,None],local=True)


def learn_metric(z_groups,s_groups,kind,seed):
    """Same rank and optimizer; match secant lengths or angles in a physical embedding."""
    z=torch.cat(z_groups);s=torch.cat(s_groups)
    gen=torch.Generator().manual_seed(seed)
    zi,zj=z[:,0],z[:,1]
    si,sj=s[:,0],s[:,1]
    g=torch.randperm(len(z),generator=gen)
    if kind.startswith("between"):
        zj=zj[g];sj=sj[g]
    dz=(zj-zi).float()
    ds=(sj-si).float()
    # Keep the physical relative units. A single scalar sets the unit of each space.
    dz=dz/dz.square().sum(1).mean().sqrt().clamp_min(1e-10)
    ds=ds/ds.square().sum(1).mean().sqrt().clamp_min(1e-10)
    target=ds@ds.T
    w=torch.nn.Parameter(torch.randn(12,dz.shape[1],generator=gen)*.15)
    opt=torch.optim.Adam([w],lr=.01)
    for _ in range(90):
        v=dz@w.T
        gram=v@v.T
        if kind.endswith("length"):
            loss=(gram.diagonal()-target.diagonal()).square().mean()
        else:
            mask=~torch.eye(len(v),dtype=torch.bool)
            loss=(gram[mask]-target[mask]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (w.T@w).detach().double()


def run(task):
    all_z,all_s,ids=training_pairs(task)
    tests=test_sets(task,set(ids))
    model=model_for(task,tests["natural"][3].shape[-1]//5).eval().requires_grad_(False)
    reader=make_reader(torch.cat([v.flatten(0,1) for v in all_z]),torch.cat([v.flatten(0,1) for v in all_s]))
    # Nonoverlapping consecutive chord rows, plus identical start-to-end rows for the short archives.
    zp=[v[:,:2] if v.shape[1]==2 else v.reshape(-1,2,v.shape[-1]) for v in all_z]
    sp=[v[:,:2] if v.shape[1]==2 else v.reshape(-1,2,v.shape[-1]) for v in all_s]
    modes=("within_angle","within_length","between_angle","between_length")
    out={"train":ids,"panels":{}}
    rows={name:{} for name in tests}
    for seed in (117,941,2027):
        metrics={k:learn_metric(zp,sp,k,seed) for k in modes}
        with torch.no_grad():
            for tag,(held,h,prev,act,y,dist) in tests.items():
                p=rollout(model,h,prev,act)
                for x,label in [(y,"real"),(p,"roll")]:
                    def store(mode,c):
                        rows[tag].setdefault(label+"_"+mode,[]).append(pair_metrics(c,dist))
                    store("native",cost(x,y,torch.eye(x.shape[-1],dtype=torch.double)))
                    for mode,m in metrics.items():
                        store(mode,cost(x,y,m))
                    for nonlinear,name in [(False,"linear"),(True,"kernel")]:
                        s,t=reader(x,nonlinear),reader(y,nonlinear)
                        store(name,physical_cost(task,s,t))
                        store(name+"_euclidean",(s[:,:,None]-t[:,None]).square().mean(-1).numpy())
    for tag,stats in rows.items():
        po={}
        for kind in ("real","roll"):
            refs=[kind+"_"+s for s in ("native","within_length","between_angle","between_length")]
            po[kind]={ref:summarize({k:v for k,v in stats.items() if k.startswith(kind+"_")},ref) for ref in refs}
        out["panels"][tag]={"held":tests[tag][0],"scores":po}
    (HERE/f"goal-state-ceiling-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,{k:v[0] for k,v in out["panels"]["natural"]["scores"]["real"]["real_native"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
