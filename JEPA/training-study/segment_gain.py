"""Can a single fitted movement gain recover the hindsight repair on held-out actions?"""
import json
import sys
import numpy as np
import torch

from choice_boundary import branch_test
from method_pilot import HERE, ROOT, model_for, panel
from transition_plans import rank


@torch.inference_mode()
def run(task):
    panels = [panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,raw = (torch.cat([p[i] for p in panels]) for i in (0,1))
    ids = np.concatenate([p[2] for p in panels])
    assert len(set(ids))==len(ids)
    test = {k:panel(task,HERE/f"{f}-{task}.npz") for k,f in (("A","separation-holdout"),("B","fresh"))}
    with np.load(HERE/f"choice-branches-{task}.npz") as file:
        branches = dict(file)
    model = model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    a = model.action_encoder(raw)
    proposals,changes = [],[]
    for j in range(5):
        start = max(j-2,0)
        out = model.predict(z[:,start:j+1],a[:,start:j+1])[:,-1]
        proposals.append((out-z[:,j]).double())
        changes.append((z[:,j+1]-z[:,j]).double())
    p,d = torch.stack(proposals,1),torch.stack(changes,1)
    q = (p*d).sum(-1)
    norm = d.square().sum(-1)
    # Optimize both scalar objectives exactly over nonnegative multipliers.
    def positive(num,den):
        return max(0.,float(num.sum()/den.sum().clamp_min(1e-20)))
    mispaired = d.norm(dim=-1,keepdim=True)*torch.nn.functional.normalize(d.roll(1,0),dim=-1)
    other = (p*mispaired).sum(-1)
    gains = {"native":1., "mse":positive(q,p.square().sum(-1)),
             "segment":positive(q*norm,q.square()),"shuffle":positive(other*(d*mispaired).sum(-1),other.square())}
    pack = {"train":ids.tolist(),"ids":{k:t[2].tolist() for k,t in test.items()},"gains":gains,"arms":{}}
    for name,scale in gains.items():
        def predict(h,act):
            out=model.predict(h,act)
            return out if scale==1 else h+scale*(out-h)
        mse={}
        for k,(tz,tu,ti) in test.items():
            assert not set(ids)&set(ti)
            state=tz[:,:1]
            act=model.action_encoder(tu)
            for j in range(5):
                out=predict(state[:,-3:],act[:,max(0,j-2):j+1])[:,-1:]
                state=torch.cat([state,out],1)
            mse[k]=(state[:,1:]-tz[:,1:]).square().mean(-1).T.tolist()
        plans=rank(task,model.action_encoder,predict)
        assert not set(plans["groups"])&set(ids)
        rec={"mse":mse,"plans":plans,"branches":branch_test(branches,model.action_encoder,predict)}
        pack["arms"][name]=rec
    (HERE/f"segment-gain-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
