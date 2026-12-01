"""Measure whether early latent error changes the dependence of action effects on history."""
import json
import sys

import numpy as np
import torch

from episodic_displacement import probe
from method_pilot import HERE,model_for


def interaction(grid):
    centered=grid-grid.mean(1,keepdim=True)
    return centered-centered.mean(0,keepdim=True)


@torch.no_grad()
def grid(m,pre,prev,actions,observed):
    n,k=actions.shape[:2]
    mid=pre[:,2:3] if observed else m.predict(pre[:,:2],m.action_encoder(prev))[:,-1:]
    h=torch.cat([pre[:,:2],mid],1).repeat_interleave(k,0)
    u=torch.cat([prev[:,None].expand(-1,k,-1,-1),actions[:,:,None]],2).flatten(0,1)
    return torch.cat([m.predict(x,m.action_encoder(a))[:,-1] for x,a in zip(h.split(64),u.split(64))]).reshape(n,k,-1).double()


def shared(task,tag="primary"):
    src="aligned-actions" if task=="reacher" else "shared-actions"
    with np.load(HERE/f"{src}-{tag}-{task}.npz") as f:
        pre,prev,act,y=[torch.from_numpy(f[k]) for k in ("pre","prefix","branches","end")]
        a=act[:,1:]
        assert torch.equal(a,a[:1].expand_as(a))
        return f["ids"].tolist(),pre,prev,a,y[:,1:].double(),f["dist"][:,1:,1:]


def evaluate(q,y,d):
    stats=probe(q,y,d)
    stats["mse"]=(q-y).square().mean((1,2)).tolist()
    stats["interaction_error"]=interaction(q-y).square().mean((1,2)).tolist()
    return stats


@torch.no_grad()
def run(task):
    ids,pre,prev,a,y,d=shared(task)
    m=model_for(task,a.shape[-1]//5)
    q=grid(m,pre,prev,a,False)
    obs=grid(m,pre,prev,a,True)
    err=y-q
    ix=interaction(err)
    teacher=interaction(obs-q)
    wrong=ix.roll(1,0)
    whole=y-y.mean(1,keepdim=True)
    truth=interaction(y)
    outputs={"native":q,"observed":obs,"true_interaction":q+ix,"other_pose":q+wrong,
             "observed_interaction":q+teacher,"other_terms":q+err-ix,"no_interaction":q-interaction(q)}
    for axis in (0,1):
        torch.testing.assert_close(ix.mean(axis),torch.zeros_like(ix.mean(axis)),rtol=0,atol=1e-10)
    out={"ids":ids,"arms":{k:evaluate(p,y,d) for k,p in outputs.items()},
         "energy":{k:t.square().mean((1,2)).tolist() for k,t in
                   (("true",truth),("action_variation",whole),("missing",ix),("all_error",err),("teacher",teacher))}}
    (HERE/f"action-interaction-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
