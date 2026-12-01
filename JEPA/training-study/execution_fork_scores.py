"""Pair simulated first-passage success with model scores on identical action menus."""
import json
import sys
import numpy as np
import torch
from execution_forks import HERE,model_for,native


def distance(task,p,g):
    if task=="pusht":
        diff=p-g
        angle=np.abs(diff[...,4])
        return np.maximum(np.linalg.norm(diff[...,:4],axis=-1)/20,np.minimum(angle,2*np.pi-angle)/(np.pi/9))
    if task=="reacher":return np.max(np.abs(p-g),axis=-1)/.05
    return np.linalg.norm(p-g,axis=-1)/(.04 if task=="cube" else 16.)


@torch.inference_mode()
def forecasts(model,d,mode="sim_start"):
    u=torch.from_numpy(d["controls"]).float()
    b,c=u.shape[:2]
    ac=model.action_encoder(u.reshape(b*c,5,-1))
    h=torch.from_numpy(d[mode])[:,None,:].expand(-1,c,-1).reshape(b*c,1,-1)
    stages=[]
    for t in range(5):
        pred=model.predict(h[:,-3:],ac[:,max(0,t-2):t+1])[:,-1:]
        stages.append(pred[:,0])
        h=torch.cat((h,pred),1)
    return torch.stack(stages,1).reshape(b,c,5,-1).numpy()


def load(task,mode):
    files=sorted(HERE.glob(f"execution-forks-{task}-{mode}-*.npz"),key=lambda p:int(p.stem.split("-")[-2]))
    chunks=[]
    for f in files:
        with np.load(f) as h:chunks.append(dict(h))
    d={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    assert len(np.unique(d["episode"]))==len(d["episode"])
    return d


def panel(task,d,pred,external,plant):
    results=[]
    def costs(x,z):
        return ((x-z)**2).sum(-1)
    for i,path in enumerate(d["physical"]):
        actual=d["sim_z"][i]
        entries=[]
        for ref in ([0] if external else range(len(path))):
            g=native(task,d["goal_state"][i]) if external else path[ref,-1]
            if task=="pusht" and external:g=d["goal_state"][i]
            goal=d["goal"][i] if external else actual[ref,-1]
            delta=distance(task,path,g)
            hit=delta<=1 if task=="cube" else delta<1
            ids=np.arange(len(path)) if plant else np.delete(np.arange(len(path)),ref)
            sim=costs(actual,goal)
            estimated=costs(pred[i],goal)
            scores=dict(native=estimated[:,-1],forecast_best5=estimated.min(1),actual_view_end=sim[:,-1],
                actual_view_best5=sim.min(1),physical_end=delta[:,-1],physical_best5=delta[:,4::5].min(1),
                reachable=delta.min(1))
            success=hit.any(1)
            def result(score):
                # Equal scores are resolved uniformly, never by the logged branch's index.
                minimum=score[ids].min()
                best=ids[score[ids]==minimum]
                return float(success[best].mean())
            entries.append(dict(rates={k:result(v) for k,v in scores.items()},random=float(success[ids].mean()),
                terminal_feasible=bool(hit[ids,-1].any()),feasible=bool(success[ids].any()),
                mixed=bool(success[ids].any() and not success[ids].all()),
                own_replay_end=float(delta[0,-1]),already=float(distance(task,native(task,d["start_state"][i]) if task!="pusht" else d["start_state"][i],g)) if external else None))
        results.append(entries)
    return results


def summarize(rows):
    keys=list(rows[0][0]["rates"])
    rates={k:np.array([[r["rates"][k] for r in q] for q in rows]) for k in keys}
    feasible=np.array([[r["feasible"] for r in q] for q in rows])
    mixed=np.array([[r["mixed"] for r in q] for q in rows])
    boot=np.random.default_rng(14521).integers(len(rows),size=(4000,len(rows)))
    def diff(a,b):
        x=(rates[a]-rates[b]).mean(1)
        return [float(x.mean()),*np.quantile(x[boot].mean(1),[.025,.975]).tolist()]
    return dict(n=len(rows),goals=int(feasible.size),feasible=int(feasible.sum()),mixed=int(mixed.sum()),
        rate={k:float(v.mean()) for k,v in rates.items()},random=np.mean([r["random"] for q in rows for r in q]),
        deltas={k:diff(k,"native") for k in keys},terminal_blindness=diff("reachable","physical_end"))


def run(task,mode,model=None):
    d=load(task,mode)
    if model is None:model=model_for(task,d["controls"].shape[-1]).eval()
    pred=forecasts(model,d)
    out={}
    for tag,external,plant in (("recorded",True,True),("recorded_unplanted",True,False),("branch_goal",False,False)):
        rows=panel(task,d,pred,external,plant)
        out[tag]=dict(summary=summarize(rows),rows=rows)
    return out


if __name__=="__main__":
    torch.set_num_threads(2)
    task,mode=sys.argv[1:3];out=run(task,mode)
    (HERE/f"execution-forks-{task}-{mode}-result.json").write_text(json.dumps(out,allow_nan=False))
    for tag,v in out.items():print(tag,v["summary"]["feasible"],v["summary"]["rate"])
