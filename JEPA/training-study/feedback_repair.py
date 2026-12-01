"""Learn the reader response lost at the observation-to-imagination boundary."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from learnable_repair import HERE,ROOT,TASKS,panel,model_for,train_probe


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer=m.pred_proj.net[-1]
    native=torch.cat([layer.weight,layer.bias[:,None]],1)
    def features(p,a):
        raw=m.predictor(p[:,-3:],a[:,-3:])
        return m.pred_proj.net[:-1](raw[:,-1])
    def head(h,w):
        return F.linear(h,w[:,:-1],w[:,-1])
    def rollout(start,a,first,following):
        path=start[:,None]
        hs=[]
        for j in range(a.shape[1]):
            h=features(path,a[:,:j+1])
            hs.append(h)
            out=head(h,first if j==0 else following)
            path=torch.cat([path,out[:,None]],1)
        return path[:,1:],torch.stack(hs,1)
    x=torch.stack([z[:,j:j+4] for j in range(3)],1).flatten(0,1)
    a0=m.action_encoder(u)
    a=torch.stack([a0[:,j:j+3] for j in range(3)],1).flatten(0,1)
    groups=ids.repeat(3)
    def get_edit(h,r,g):
        w,b,opt=train_probe(h.double(),r.double(),g)
        return torch.cat([w.T,b[:,None]],1).float(),opt
    factual=torch.stack([features(x[:,:j+1],a[:,:j+1]) for j in range(3)],1)
    obs_edit,opt_obs=get_edit(factual[:,1],x[:,2]-head(factual[:,1],native),groups)
    pack={"train":ids.tolist(),"observer_penalty":opt_obs,"settings":{}}
    for setting,base in (("deployed",native),("calibrated",native+obs_edit)):
        init,ih=rollout(x[:,0],a,base,base)
        teacher=head(factual,base)
        h=ih[:,1:].flatten(0,1)
        g=groups.repeat(2)
        response=teacher[:,1:]-init[:,1:]
        truth=x[:,2:]-init[:,1:]
        # Two consecutive descendants of each of three windows per episode stay together.
        wrong=response.reshape(len(ids),3,2,-1).roll(1,0).reshape_as(response)
        raw_targets={"counterfactual":response,"observed":truth,"wrong":wrong}
        edits={}
        penalties={}
        for key,y in raw_targets.items():
            edits[key],penalties[key]=get_edit(h,y.flatten(0,1),g)
        # Matched first-step output at evaluation. Also impose the same learned edit on the first step as a control.
        heads={k:(base,base+d) for k,d in edits.items()}
        heads.update(base=(base,base),all_steps=(base+edits["counterfactual"],base+edits["counterfactual"]))
        sets={}
        for name,path in (("primary",HERE/f"separation-holdout-{task}.npz"),("repeat",HERE/f"fresh-{task}.npz")):
            tz,tu,tids=panel(task,path)
            assert not set(tids).intersection(ids)
            ta=m.action_encoder(tu)
            rows={}
            for k,(first,following) in heads.items():
                pred,_=rollout(tz[:,0],ta,first,following)
                rows[k]=(pred-tz[:,1:]).square().mean(-1).T.tolist()
            assert np.array_equal(rows["base"][0],rows["counterfactual"][0])
            sets[name]={"ids":tids.tolist(),"mse":rows}
        pack["settings"][setting]={"penalties":penalties,"eval":sets}
    (HERE/f"feedback-repair-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print("feedback",task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task)
