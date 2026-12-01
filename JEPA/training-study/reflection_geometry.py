"""Compare odd and even contributions to action choice on physically replayed branches."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,model_for,panel
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.inference_mode()
def run(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    ids=np.concatenate([v[2] for v in parts])
    z,u=(torch.cat([v[i] for v in parts]) for i in (0,1))
    model=model_for(task,u.shape[-1]//5).eval()
    bank=z[:,2]-model.predict(z[:,:2],model.action_encoder(u[:,:2]))[:,-1]
    panels=test_sets(task,set(ids))
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as d:
            panels["confirmation"]=(d["ids"].tolist(),*(torch.from_numpy(d[k]) for k in ("pre","prefix","branches","end")),d["dist"])
    out={}
    for name,(groups,pre,prev,act,y,dist) in panels.items():
        n,k=act.shape[:2]
        assert not set(groups)&set(ids)
        h=pre[:,:2]
        center=model.predict(h,model.action_encoder(prev))[:,-1]
        e=pre[:,2]-center
        commands=model.action_encoder(torch.cat((prev[:,None].expand(-1,k,-1,-1),act[:,:,None]),2).flatten(0,1))
        def step(x):
            history=torch.cat((h,x[:,None]),1).repeat_interleave(k,0)
            return torch.cat([model.predict(a,b)[:,-1] for a,b in zip(history.split(64),commands.split(64))]).reshape(n,k,-1).double()
        base=step(center)
        def score(p,var=0):
            cost=(p[:,:,None]-y[:,None]).square().mean(-1)+var
            metrics=pair_metrics(cost.numpy(),dist)
            metrics["mse"]=(p-y).square().mean((1,2)).tolist()
            return metrics
        actual,mirror=step(center+e),step(center-e)
        odd=(actual-mirror)/2
        even=(actual+mirror)/2-base
        torch.testing.assert_close(base+even+odd,actual)
        result={"native":score(base),"actual":score(actual),"reflected":score(mirror),
                "odd":score(base+odd),"even":score(base+even)}
        # Measured amplitude and wrong direction distinguish error scale from orientation.
        gen=torch.Generator().manual_seed(50831)
        directions=torch.randn(e.shape,generator=gen)
        directions=directions*e.norm(dim=1,keepdim=True)/directions.norm(dim=1,keepdim=True).clamp_min(1e-9)
        result["random_even"]=score((step(center+directions)+step(center-directions))/2)
        # These donors are strictly separate episodes. No observed middle image enters these arms.
        picks=torch.stack([torch.randperm(len(bank),generator=gen)[:8] for _ in groups])
        mean=torch.zeros_like(base)
        moment=torch.zeros_like(base[:,:,0])
        for j in range(8):
            noise=bank[picks[:,j]]
            for sign in (-1,1):
                q=step(center+sign*noise)
                mean+=q/16
                moment+=q.square().mean(-1)/16
        var=(moment-mean.square().mean(-1)).clamp_min(0)[:,:,None]
        result["training_bank"]=score(mean)
        result["training_bank_risk"]=score(mean,var)
        out[name]={"ids":groups,"arms":result}
    (HERE/f"reflection-geometry-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
