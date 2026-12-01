"""Use an already observed mistake to correct future predictions on unseen histories."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from single_center import regression
from witness_switch import pair_metrics


def forecast(m, history, controls):
    z=history
    a=m.action_encoder(controls)
    for j in range(history.shape[1]-1,controls.shape[1]):
        state=m.predict(z[:,-3:],a[:,max(0,j-2):j+1])[:,-1:]
        z=torch.cat((z,state),1)
    return z[:,-1]


def signals(m, hist, cmd):
    origin=hist[:,-1]
    previous=forecast(m,hist[:,:-1],cmd[:,:hist.shape[1]-1])
    e=origin-previous
    p=forecast(m,hist,cmd)
    shadow=forecast(m,torch.cat((hist[:,:-1],previous[:,None]),1),cmd)
    revision=p-shadow
    return [v.double() for v in (p,origin,e,revision,origin-hist[:,-2])]


def features(sig, arm):
    p,z,e,r,v=sig
    return {"ordinary":[z,p],"error":[z,p,e],"revision":[z,p,r],"velocity":[z,p,v],
            "shuffled":[z,p,e],"history":[z,p,v,e]}[arm]


def normalized(train,views,indices):
    xs,ys=[],[[] for _ in views]
    for j,col in enumerate(train):
        ref=col[indices]
        scale=ref.std(0).clamp_min(1e-5)*col.shape[-1]**.5
        xs.append((col-ref.mean(0))/scale)
        for out,query in zip(ys,views):
            out.append((query[j]-ref.mean(0))/scale)
    return torch.cat(xs,-1),[torch.cat(q,-1) for q in ys]


def test_panel(m,task,src,horizon,tag):
    ids,pre,prev,arms,end,dist=src
    n,k=arms.shape[:2]
    cmd=torch.cat((prev[:,None].expand(n,k,2,-1),arms[:,:,None]),2)
    if horizon==2:
        stem="motion-follow-confirm" if tag=="confirmation" else "aligned-follow" if task=="reacher" else "motion-follow"
        with np.load(HERE/f"{stem}-{task}.npz") as f:
            np.testing.assert_array_equal(ids,f["ids"])
            cmd=torch.cat((cmd,torch.from_numpy(f["action"])[:,None].expand(n,k,1,-1)),2)
            end,dist=torch.from_numpy(f["end"]),f["dist"]
    all_sig=signals(m,pre.repeat_interleave(k,0),cmd.flatten(0,1))
    return ids,[v.reshape(n,k,-1) for v in all_sig],end.double(),dist


def measured(p,y,physical):
    c=(p[:,:,None]-y[:,None]).square().mean(-1)
    stats=pair_metrics(c.numpy(),physical)
    stats["mse"]=(p-y).square().mean((1,2)).tolist()
    return stats


@torch.inference_mode()
def run(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    ids=np.concatenate([x[2] for x in parts])
    assert len(ids)==len(set(ids))
    z,u=(torch.cat([x[k] for x in parts]) for k in (0,1))
    m=model_for(task,u.shape[-1]//5).eval()
    sets=test_sets(task,set(ids))
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as f:
            sets["confirmation"]=(f["ids"].tolist(),*(torch.from_numpy(f[k]) for k in ("pre","prefix","branches","end")),f["dist"])
    result={}
    for horizon in (1,2):
        test={k:test_panel(m,task,v,horizon,k) for k,v in sets.items() if horizon==1 or k in ("natural","confirmation")}
        steps=4-horizon
        starts=torch.arange(steps).repeat(len(ids))
        row=torch.arange(len(ids)).repeat_interleave(steps)
        hist=z[row[:,None],starts[:,None]+torch.arange(3)]
        cmd=u[row[:,None],starts[:,None]+torch.arange(2+horizon)]
        ts=signals(m,hist,cmd)
        residual=z[row,starts+2+horizon].double()-ts[0]
        out={"tests":{k:v[0] for k,v in test.items()},"native":{k:measured(v[1][0],v[2],v[3]) for k,v in test.items()},"splits":{}}
        for seed in SEEDS:
            order=np.random.default_rng(seed).permutation(len(ids))
            tr,cal=(np.flatnonzero(np.isin(row.numpy(),sel)) for sel in (order[:80],order[80:]))
            entry={"train":ids[order[:80]].tolist(),"arms":{},"gains":{}}
            for arm in ("ordinary","error","revision","velocity","shuffled","history","scalar","shadow_scalar"):
                s=list(ts)
                if arm=="shuffled":
                    s[2]=s[2].clone()
                    for part in (tr,cal):
                        s[2][part]=s[2][part].roll(steps,0)
                testsigs=[list(v[1]) for v in test.values()]
                if arm=="shuffled":
                    for q in testsigs:
                        q[2]=q[2].roll(1,0)
                if arm in ("scalar","shadow_scalar"):
                    offset=2 if arm=="scalar" else 3
                    d=s[offset][tr]
                    alpha=(d*residual[tr]).sum()/d.square().sum().clamp_min(1e-15)
                    entry["gains"][arm]=float(alpha)
                    shifts=[q[offset]*alpha for q in testsigs]
                else:
                    x,queries=normalized(features(s,arm),[features(q,arm) for q in testsigs],tr)
                    shifts=regression(x,residual,tr,cal,residual[cal],queries)
                entry["arms"][arm]={name:measured(v[1][0]+delta,v[2],v[3]) for (name,v),delta in zip(test.items(),shifts)}
            out["splits"][str(seed)]=entry
        result[str(horizon)]=out
    (HERE/f"causal-prefix-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
