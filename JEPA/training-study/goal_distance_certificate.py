"""Check exact Euclidean realizability of the task ruler, separately from ranking accuracy."""
import json
import sys

import numpy as np
from action_plane_summary import summarize
from method_pilot import HERE
from trace_offset import test_sets
from witness_switch import pair_metrics


def study(dist):
    dist=np.asarray(dist,np.float64)
    np.testing.assert_allclose(dist,dist.swapaxes(1,2),atol=1e-6)
    sq=dist**2
    gram=-.5*(sq-sq.mean(1,keepdims=True)-sq.mean(2,keepdims=True)+sq.mean((1,2),keepdims=True))
    w,v=np.linalg.eigh(gram)
    scale=np.maximum(w[:,-1],1e-15)
    negative=(-w.clip(max=0)).sum(1)
    positive=w.clip(min=0).sum(1)
    substantial=w[:,0]<-1e-5*scale
    corrected=(v*w.clip(min=0)[:,None,:])@v.swapaxes(1,2)
    diag=corrected.diagonal(axis1=1,axis2=2)
    ed=(diag[:,:,None]+diag[:,None,:]-2*corrected).clip(min=0)
    rows={"ruler":[pair_metrics(sq,dist)],"psd":[pair_metrics(ed,dist)]}
    return {"starts":len(w),"negative_eigen_starts":int(substantial.sum()),
            "negative_over_positive_pct":float(100*negative.sum()/max(1e-16,positive.sum())),
            "projection":summarize(rows,"ruler")["psd"]}


if __name__=="__main__":
    for name in sys.argv[1:]:
        out={tag:study(panel[5]) for tag,panel in test_sets(name,set()).items()}
        (HERE/f"goal-distance-certificate-{name}.json").write_text(json.dumps(out,allow_nan=False))
        print(name,out["natural"],flush=True)
