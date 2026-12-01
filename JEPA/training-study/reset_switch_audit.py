"""Factor the genuine 25-step PushT switch gap on held-out reset poses."""
import json
import numpy as np
import torch
from choice_cycles import measure
from fork_switch_fit import rollout
from method_pilot import HERE,model_for
from switch_capacity import capacity


@torch.no_grad()
def run():
    with np.load(HERE/"logged-forks-pusht.npz") as f:
        ids=f["groups"]
        test=np.random.default_rng(2112701).permutation(len(ids))[:60]
        x,y,u=[torch.from_numpy(f[k][test]) for k in ("start","end","actions")]
        dist=f["dist"][test].astype("float64")
    m=model_for("pusht",2).eval().requires_grad_(False)
    _,p=rollout(m,x[:,:1].expand_as(x),u)
    p,y=p.double(),y.double()
    # Replace either the mean of a menu or the differences between its endpoints.
    # These diagnostic operations use actual endpoints and are unavailable during planning.
    pc,yc=p.mean(1,keepdim=True),y.mean(1,keepdim=True)
    out={"ids":ids[test].tolist(),"arms":{}}
    for name,q in (("native",p),("mean",p-pc+yc),("difference",y-yc+pc),("end",y)):
        cost=(q[:,:,None]-y[:,None]).square().mean(-1)
        out["arms"][name]={"capacity":capacity(q,y,dist),"cycles":measure(cost,torch.from_numpy(dist))}
    native=out["arms"]["native"]["capacity"]
    end=out["arms"]["end"]["capacity"]
    for name,control in (("mean",native),("difference",end)):
        np.testing.assert_allclose(out["arms"][name]["capacity"]["threshold"],control["threshold"])
    (HERE/"reset-switch-audit-pusht.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
