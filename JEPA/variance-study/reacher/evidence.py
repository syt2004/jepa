"""Summarize joint-angle endpoints, physical repeat checks, and query-level effects."""
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyze import analyze

def summarize():
    data=np.load(HERE/"endpoints.npz")
    states=np.load(HERE/"states.npz")
    rows,metrics=analyze("reacher","alias",data["z"],data["goal"],data["pred"])
    native_rows,fixed_metrics=analyze("reacher","fixed",data["native"][:,:,None,:],data["goal"],data["pred"])
    diffs=states["state"][:,:,:, :2]-states["goal_state"][:,None,None,:2]
    success=(abs(diffs)<0.05).all(axis=-1)
    z=data["z"].astype(float)
    var=z.var(axis=2).sum(axis=-1)
    c=((z-data["goal"][:,None,None,:])**2).sum(axis=-1).mean(axis=2)
    physical={}
    for decision in ["point","optimal","deployed","plus_oracle_variance"]:
        k=np.array([row[decision] for row in rows])
        q=np.arange(len(rows))
        physical[decision]=dict(branch_terminal_success_fraction=float(success[q,k,1:].mean()),
                                expected_joint_squared_distance_rad2=float(data["physical"][q,k].mean()))
    result=dict(alias=metrics,fixed=fixed_metrics,
                repeat_state_max=float(abs(states["repeat"]-states["state"][:,:,0]).max()),
                archived_goal_max_error_rad=float(abs(states["archive_goal"]-states["goal_state"][:,:2]).max()),
                donor_distance_min_median_max_rad=np.percentile(states["donor_distance"],[0,50,100]).tolist(),
                relative_variance_spread_median=float(np.median(np.ptp(var,axis=1)/np.ptp(c,axis=1))),
                endpoint_variance_fraction_median=float(np.median(var/c)),physical=physical)
    (HERE/"evidence.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    summarize()
