"""Compare two middle-state repairs with equal one-step MSE and identical current choices."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,model_for
from postponed_choice import directions,equal_budget


@torch.no_grad()
def run(task,confirm=False):
    first = "segment-validation-branches" if confirm else "aligned-natural" if task=="reacher" else "choice-branches"
    second = "motion-follow-confirm" if confirm else "aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{first}-{task}.npz") as p,np.load(HERE/f"{second}-{task}.npz") as q:
        np.testing.assert_array_equal(p["ids"],q["ids"])
        ids=p["ids"].tolist()
        pre,x,prev,actions = [torch.from_numpy(p[k]) for k in ("pre","end","prefix","branches")]
        y,last = torch.from_numpy(q["end"]),torch.from_numpy(q["action"])
        physical = torch.from_numpy(q["dist"]).double()
    m = model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
    z = torch.cat([pre[:,1:],x[:,:1],y[:,:1]],1)
    emb = m.action_encoder(torch.cat([prev[:,-1:],actions[:,:1],last],1))
    groups,k = x.shape[:2]
    result = {"ids":ids,"rows":[]}
    for j in range(1,k):
        other = m.action_encoder(actions[:,j:j+1])[:,0]
        now,future,v,fraction = directions(m,z,emb,other)
        act = torch.stack([emb,torch.stack([emb[:,0],other,emb[:,2]],1)],1).flatten(0,1)
        past = z[:,:2].repeat_interleave(2,0)
        p = m.predict(past,act[:,:2])[:,-1].double().reshape(groups,2,-1)
        error = x[:,0].double()-p[:,0]
        residual = error-now*(error*now).sum(1,keepdim=True)
        shift = v*(v*error).sum(1,keepdim=True)
        unit = torch.nn.functional.normalize(residual,dim=-1,eps=1e-15)
        mirror = 2*unit*(shift*unit).sum(1,keepdim=True)-shift
        def energy(a):
            return a.square().sum(1)
        torch.testing.assert_close(energy(shift),energy(mirror),rtol=1e-9,atol=1e-11)
        torch.testing.assert_close(energy(error-shift),energy(error-mirror),rtol=1e-9,atol=1e-11)
        def margin(ends,goals):
            return ((ends[:,1:2]-goals).square()-(ends[:,:1]-goals).square()).sum(-1)
        plus,minus=equal_budget(error,now,future)
        options = {"base":torch.zeros_like(shift),"later":shift,"mirror":mirror,"plus":plus,"minus":minus}
        row = {"fraction":fraction.tolist(),"options":{}}
        mask = [t for t in range(k) if t not in (0,j)]
        for key,c in options.items():
            state = p+c[:,None]
            delta = margin(state,x.double())-margin(p,x.double())
            assert delta.abs().max()<1e-7
            ctx = torch.cat([past,state.float().flatten(0,1)[:,None]],1)
            post = m.predict(ctx,act)[:,-1].reshape(groups,2,-1).double()
            gap = margin(post,y.double())
            left,right = physical[:,0],physical[:,j]
            actual = (left+right)/2+(left-right)*gap.sign()/2
            lost = actual-torch.minimum(left,right)
            row["options"][key] = {"unseen":lost[:,mask].mean(1).tolist(),"logged_goal":lost[:,0].tolist(),
                                   "gap":gap[:,0].tolist(),"all_gaps":gap[:,mask].tolist(),
                                   "middle_error":energy(error-c).tolist()}
        result["rows"].append(row)
    tag = "confirm-" if confirm else ""
    (HERE/f"postponed-pair-{tag}{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
