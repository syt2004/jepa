"""Detect incompatible action rankings using symmetric physical distances only for evaluation."""
from itertools import combinations
import json
import sys

import numpy as np
import torch
from action_plane_summary import summarize
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from target_bisector import cost
from trace_offset import test_sets
from witness_switch import pair_metrics


def gaps(c):
    i,j,k=np.array(list(combinations(range(c.shape[1]),3))).T
    return np.stack((c[:,j,i]-c[:,k,i],c[:,k,j]-c[:,i,j],c[:,i,k]-c[:,j,k]),-1)


def projection(c):
    skew=c-c.transpose(0,2,1)
    potential=skew.mean(2)
    return c-.5*(skew-potential[:,:,None]+potential[:,None])


def measure(c,phys):
    oracle=gaps(phys)
    truth=gaps(c)
    cycle=(truth.min(-1)>1e-12)|(truth.max(-1)<-1e-12)
    eligible=np.abs(oracle)>.01
    errors=(truth*oracle<0)&eligible
    coherent=(np.abs(oracle).min(-1)>.01)
    assert not ((oracle.min(-1)>1e-12)|(oracle.max(-1)<-1e-12)).any()
    return {"cycles":int(cycle.sum()),"triples":cycle.size,"affected_starts":int(cycle.any(1).sum()),
            "clear_cycles":int((cycle&coherent).sum()),"clear_triples":int(coherent.sum()),
            "errors_in_cycles":int((errors&cycle[:,:,None]).sum()),"errors":int(errors.sum()),
            "eligible_comparisons":int(eligible.sum())}


@torch.no_grad()
def run(task):
    out={}
    for tag,(ids,h,pre,act,y,phys) in test_sets(task,set()).items():
        m=model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
        p=rollout(m,h,pre,act).double().numpy()
        y=y.double().numpy()
        c=cost(p,y)
        cc=projection(c)
        v=(cc-cc.transpose(0,2,1)).mean(2)
        symmetric=cc+v[:,None]
        np.testing.assert_allclose(symmetric,symmetric.transpose(0,2,1),atol=1e-11)
        variants={"ordinary":c,"projection":cc,"symmetric":.5*(c+c.transpose(0,2,1)),
                  "both_predicted":cost(p,p),"both_observed":cost(y,y)}
        rank={k:[pair_metrics(a,phys)] for k,a in variants.items()}
        out[tag]={"ids":ids,"diagnostic":{k:measure(a,phys) for k,a in variants.items()},
                  "accuracy":summarize(rank,"ordinary")}
        assert not out[tag]["diagnostic"]["projection"]["cycles"]
    (HERE/f"ordinal-circulation-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["natural"]["diagnostic"]["ordinary"],out["natural"]["accuracy"]["projection"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
