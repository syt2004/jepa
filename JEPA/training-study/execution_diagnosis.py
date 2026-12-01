"""Paired execution outcomes under the native cost and intermediate-observation interventions."""
import json
import sys
import numpy as np
import torch
from execution_fork_scores import load,forecasts,distance
from execution_forks import HERE,ROOT,model_for,native


@torch.inference_mode()
def anchored(model,d,wrong=False):
    actions=torch.from_numpy(d["controls"]).float()
    b,c=actions.shape[:2]
    tokens=model.action_encoder(actions.reshape(b*c,5,-1))
    true=torch.from_numpy(d["sim_z"])
    if wrong:true=true.roll(1,1)
    history=torch.from_numpy(d["sim_start"])[:,None,None].expand(-1,c,1,-1)
    h=torch.cat((history,true[:,:,:2]),2).reshape(b*c,3,-1)
    for t in range(2,5):
        z=model.predict(h[:,-3:],tokens[:,t-2:t+1])[:,-1:]
        h=torch.cat((h,z),1)
    return z[:,0].reshape(b,c,-1).numpy()


def source_goal(task,d,i):
    return d["goal_state"][i] if task=="pusht" else native(task,d["goal_state"][i])


def evaluate(task,mode):
    d=load(task,mode)
    model=model_for(task,d["controls"].shape[-1]).eval()
    p=forecasts(model,d)
    p_arch=forecasts(model,d,"archive_start")
    right=anchored(model,d)
    wrong=anchored(model,d,True)
    tags=["archive"] if mode.startswith("search") or mode=="paired" else ["archive","archive_donors","achieved","achieved_donors"]
    panels={key:[] for key in tags}
    threshold=lambda a: a<=1 if task=="cube" else a<1
    cem=None
    flags=None
    if mode.startswith("search"):
        cem=json.loads((ROOT/("factual-support" if mode=="search-a" else "prospective")/task/"cem.json").read_text())
        verified=HERE/f"execution-flags-{task}-{mode}.json"
        if verified.exists():flags=json.loads(verified.read_text())["rows"]
    for i,path in enumerate(d["physical"]):
        for tag in tags:
            achieved=tag.startswith("achieved"); outside_only=tag.endswith("donors")
            for ref in range(len(path)) if achieved else [0]:
                g=path[ref,-1] if achieved else source_goal(task,d,i)
                y=d["sim_z"][i,ref,-1] if achieved else d["goal"][i]
                sim=d["sim_z"][i]
                delta=distance(task,path,g); hit=threshold(delta).any(1)
                geometric=hit.copy()
                if flags is not None:
                    assert flags[i]["episode"]==int(d["episode"][i])
                    hit=np.array([flags[i][k] is not None for k in ("original","searched")])
                mask=np.arange(len(hit))!=ref if outside_only else np.ones(len(hit),dtype=bool)
                pool=np.flatnonzero(mask)
                def mse(z):return np.square(z-y).sum(-1)
                costs=dict(native=mse(p[i,:,-1]),archive_start=mse(p_arch[i,:,-1]),any5=mse(p[i]).min(1),
                    reset10=mse(right[i]),wrong10=mse(wrong[i]),observed25=mse(sim[:,-1]),observed_any5=mse(sim).min(1),
                    physical25=delta[:,-1],physical5=delta[:,4::5].min(1),physical_all=delta.min(1))
                def select(s):
                    idx=pool[s[pool]==s[pool].min()]
                    return float(hit[idx].mean())
                rates={k:select(s) for k,s in costs.items()}
                if cem:
                    np.testing.assert_allclose(costs["archive_start"],[cem[i]["start"],cem[i]["final"]],rtol=.002,atol=.002)
                initial=d["start_state"][i] if task=="pusht" else native(task,d["start_state"][i])
                panels[tag].append(dict(q=i,episode=int(d["episode"][i]),ref=ref,outside=bool(not threshold(distance(task,initial,g))),
                    feasible=bool(hit[pool].any()),mixed=bool(hit[pool].any() and not hit[pool].all()),rate=rates,
                    simulated_original=bool(hit[0]),original_end=bool(threshold(delta[0,-1])),
                    geometric_pair=geometric.tolist() if cem else None,
                    searched_hit=bool(hit[1]) if cem else None,searched_end=bool(threshold(delta[1,-1])) if cem else None,
                    searched_score_better=bool(costs["archive_start"][1]<costs["archive_start"][0]) if cem else None,
                    simulated_prefers_original=bool(costs["observed25"][0]<costs["observed25"][1]) if cem else None))
    return panels


if __name__=="__main__":
    torch.set_num_threads(2)
    task,mode=sys.argv[1:3]
    panels=evaluate(task,mode)
    (HERE/f"execution-diagnosis-{task}-{mode}.json").write_text(json.dumps(panels,allow_nan=False))
    for k,rows in panels.items():
        print(task,mode,k,len(rows),{s:round(sum(x["rate"][s] for x in rows),2) for s in rows[0]["rate"]},flush=True)
