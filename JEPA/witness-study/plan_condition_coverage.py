import hashlib
import json

import numpy as np
import torch

from plan_condition import BASE,DEST,TASK,bank,cases,infer,load,risk


if __name__=="__main__":
    torch.set_num_threads(1)
    _,pack,pairs,actions=cases(TASK,BASE)
    with (BASE/"transition.pt").open("rb") as f:
        net=torch.jit.load(f)
    prior=np.load(BASE/"prior.npz")["state"]
    eps,_,_,edits,_=bank()
    lookup={ep:i for i,ep in enumerate(eps)}
    old=[load(DEST/arm/"scores.json") for arm in ("a","b")]
    obs=load(DEST/"observer.json")
    output=[]
    for i,(p,o) in enumerate(zip(pairs,obs,strict=True)):
        q=p["q"]
        x,w=infer(net,prior,o["pose"],o["goal"],actions[i])
        weights=w["both"]
        order=np.argsort(-weights,kind="stable")
        keep=order[:np.searchsorted(np.cumsum(weights[order]),.95)+1]
        assert weights[keep].sum()>=.95-1e-10
        changes=edits[[lookup[e] for e in o["donors"]]]
        values=np.stack([risk(net,x,a+changes,o["goal"]) for a in actions[i]])
        np.testing.assert_allclose(values@weights,[v[i]["both"] for v in old],atol=1e-8)
        diff=values[1]-values[0]
        lo,hi=diff[keep].min(),diff[keep].max()
        output.append(dict(q=q,episode=p["episode"],mass=float(weights[keep].sum()),n=len(keep),
                        lower=float(lo),upper=float(hi),mean=float(diff@weights),
                        vote=int(lo>1e-12)-int(hi< -1e-12)))
    count=sum(bool(r["vote"]) for r in output)
    top=set(np.argsort([-abs(r["mean"]) for r in output],kind="stable")[:count])
    for i,r in enumerate(output):
        r["same_coverage"]=int(np.sign(r["mean"])) if i in top else 0
    output_file=DEST/"coverage.json"
    output_file.write_text(json.dumps(output,allow_nan=False))
    output_file.with_suffix(".sha256").write_text(hashlib.sha256(output_file.read_bytes()).hexdigest())
    print("covered",count,"of",len(output))
