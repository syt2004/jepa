"""Separate pair-midpoint and action-contrast error using the same rendered outcomes and task."""
import json
import sys
import numpy as np
import torch
from execution_fork_scores import forecasts,load
from execution_forks import HERE,model_for


def run(task,mode):
    d=load(task,mode)
    model=model_for(task,d["controls"].shape[-1]).eval()
    p=forecasts(model,d)[:,:,-1].astype(float)
    z=d["sim_z"][:,:,-1].astype(float)
    g=d["goal"][:,None]
    error=p-z
    common=error.mean(1,keepdims=True)
    contrast=error-common
    ec=np.square(common).sum(-1,keepdims=True)
    ed=np.square(contrast).sum(-1,keepdims=True).mean(1,keepdims=True)
    removed=.9*np.minimum(ec,ed)
    def fraction(energy):
        return 1-np.sqrt(np.maximum(0,1-removed/np.maximum(energy,1.e-20)))
    states=dict(native=p,midpoint=p-common,action_contrast=p-contrast,both=z,
        equal_midpoint=p-common*fraction(ec),equal_contrast=p-contrast*fraction(ed))
    def mse(x):return np.square(x-z).sum(-1).mean(1)
    np.testing.assert_allclose(mse(states["equal_midpoint"]),mse(states["equal_contrast"]),atol=1.e-8)
    old=json.loads((HERE/f"execution-diagnosis-{task}-{mode}.json").read_text())["archive"]
    rows=[]
    for i,case in enumerate(old):
        hit=np.array([case["simulated_original"],case["searched_hit"]])
        choices={};costs={}
        for key,v in states.items():
            s=np.square(v[i]-g[i]).sum(-1)
            choices[key]=float(hit[s==s.min()].mean())
            costs[key]=float(s[1]-s[0])
        assert choices["native"]==case["rate"]["native"] and choices["both"]==case["rate"]["observed25"]
        rows.append(dict(q=i,episode=case["episode"],success=choices,advantage=costs,pass_before_search=case["simulated_original"],
            pass_after_search=case["searched_hit"],midpoint_energy=float(ec[i,0,0]),contrast_energy=float(ed[i,0,0])))
    (HERE/f"execution-error-parts-{task}-{mode}.json").write_text(json.dumps(rows,allow_nan=False))
    print(task,mode,{k:sum(r["success"][k] for r in rows) for k in states},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2);run(*sys.argv[1:3])
