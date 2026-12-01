"""How does a common next action transport the state differences created by earlier actions?"""
import json
import sys

import numpy as np
import torch
from method_pilot import HERE,model_for
from motion_train import choose


@torch.no_grad()
def follow_scores(model,task):
    with np.load(HERE/f"choice-branches-{task}.npz") as first, np.load(HERE/f"motion-follow-{task}.npz") as second:
        np.testing.assert_array_equal(first["ids"],second["ids"])
        pre,x,prefix,action=[torch.from_numpy(first[k]) for k in ("pre","end","prefix","branches")]
        y,common=torch.from_numpy(second["end"]).double(),torch.from_numpy(second["action"])
        dist,ids=second["dist"],second["ids"]
    model.eval()
    n,k=x.shape[:2]
    h=torch.cat([pre[:,None,1:].expand(n,k,2,-1),x[:,:,None]],2).flatten(0,1)
    ac=torch.cat([prefix[:,None,-1:].expand(n,k,1,-1),action[:,:,None],common[:,None].expand(n,k,1,-1)],2).flatten(0,1)
    out=torch.cat([model.predict(q,model.action_encoder(a))[:,-1] for q,a in zip(h.split(48),ac.split(48))]).reshape_as(y).double()
    def center(t):
        return t-t.mean(1,keepdim=True)
    previous,target=center(x.double()),center(y)
    energy=lambda v:v.square().sum((1,2)).tolist()
    def regret(p):
        c=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
        r,b=choose(c,dist,True)
        return (r-b).mean(1).tolist()
    return {"ids":ids.tolist(),"target_energy":energy(target),"copy_error":energy(previous-target),
            "forecast_error":energy(center(out)-target),"forecast_regret":regret(out),"copy_regret":regret(x.double()),
            "true_regret":regret(y)}


@torch.no_grad()
def cross_history(model,task):
    with np.load(HERE/f"choice-branches-{task}.npz") as first,np.load(HERE/f"motion-follow-{task}.npz") as second:
        pre,x,prefix,action=[torch.from_numpy(first[k]) for k in ("pre","end","prefix","branches")]
        y,common=torch.from_numpy(second["end"]).double(),torch.from_numpy(second["action"])
        dist,ids=second["dist"],second["ids"]
    n,k=x.shape[:2]
    def forecast(h,a):
        return torch.cat([model.predict(q,model.action_encoder(c))[:,-1] for q,c in zip(h.split(48),a.split(48))])
    h=pre[:,None].expand(n,k,3,-1).flatten(0,1)
    a=torch.cat([prefix[:,None].expand(n,k,2,-1),action[:,:,None]],2).flatten(0,1)
    imagined=forecast(h,a).reshape_as(x)
    target=y-y.mean(1,keepdim=True)
    scores={}
    for key,state in (("real",x),("predicted",imagined)):
        # Index i selects the state, j the previous action. All receive the same next command.
        hist=torch.cat([pre[:,None,1:].expand(n,k,2,-1),state[:,:,None]],2)
        controls=torch.cat([prefix[:,None,-1:].expand(n,k,1,-1),action[:,:,None],common[:,None].expand(n,k,1,-1)],2)
        hist=hist[:,:,None].expand(n,k,k,3,-1).flatten(0,2)
        controls=controls[:,None].expand(n,k,k,3,-1).flatten(0,2)
        grid=forecast(hist,controls).reshape(n,k,k,-1).double()
        ix=torch.arange(k)
        for mode,output in (("matched",grid[:,ix,ix]),("state_only",grid.mean(2)),("action_history_only",grid.mean(1))):
            response=output-output.mean(1,keepdim=True)
            cost=(output[:,:,None]-y[:,None]).square().mean(-1).numpy()
            got,best=choose(cost,dist,True)
            scores[f"{key}_{mode}"]={"error":(response-target).square().sum((1,2)).tolist(),"regret":(got-best).mean(1).tolist()}
    return {"ids":ids.tolist(),"energy":target.square().sum((1,2)).tolist(),"scores":scores}


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        with np.load(HERE/f"choice-branches-{task}.npz") as d:
            action_dim=d["branches"].shape[-1]//5
        m=model_for(task,action_dim).eval()
        score=follow_scores(m,task)
        (HERE/f"motion-native-follow-{task}.json").write_text(json.dumps(score,allow_nan=False))
        diag=cross_history(m,task)
        (HERE/f"motion-source-{task}.json").write_text(json.dumps(diag,allow_nan=False))
