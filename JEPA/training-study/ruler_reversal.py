"""Compare two task qualifications on exactly the same physical endpoints and goals."""
from itertools import combinations
import json
import sys
import numpy as np
from action_frame_coordinates import run as replay
from method_pilot import HERE


def measure(task):
    ids,s,original=replay(task,return_states=True)
    delta=s[:,:,None]-s[:,None]
    if task=="pusht":
        first=np.linalg.norm(delta[...,:2],axis=-1)/20
        ang=np.abs(np.arctan2(np.sin(delta[...,4]),np.cos(delta[...,4])))/(np.pi/9)
        second=np.maximum(np.linalg.norm(delta[...,2:4],axis=-1)/20,ang)
    elif task=="reacher":
        d=np.abs(np.arctan2(np.sin(delta),np.cos(delta)))/.05
        first,second=d[...,0],d[...,1]
    elif task=="cube":
        first=np.linalg.norm(delta[...,:2],axis=-1)/.04
        second=np.abs(delta[...,2])/.04
    else:
        first,second=np.abs(delta[...,0])/16,np.abs(delta[...,1])/16
    # Weighted Euclidean preferences express finite trade-offs, and retain both quantities.
    m1=np.hypot(2*first,second)
    m2=np.hypot(first,2*second)
    k=s.shape[1]
    i,j,g=np.array([(i,j,g) for i,j in combinations(range(k),2) for g in range(k) if g not in (i,j)]).T
    def compare(a,b,threshold):
        lhs=a[:,i,g]-a[:,j,g]
        rhs=b[:,i,g]-b[:,j,g]
        mask=(np.abs(lhs)>threshold)&(np.abs(rhs)>threshold)
        opposed=mask&(lhs*rhs<0)
        return {"eligible":int(mask.sum()),"opposed":int(opposed.sum()),"affected_starts":int(opposed.any(1).sum())}
    out={"ids":ids,"tests":{str(c):{name:compare(left,right,c) for name,left,right in (
        ("reweighted",m1,m2),("exclusive",first,second),("task_vs_first",original,m1),("task_vs_second",original,m2))}
                         for c in (.01,.1,.25)}}
    (HERE/f"ruler-reversal-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["tests"]["0.1"],flush=True)


if __name__=="__main__":
    measure(sys.argv[1])
