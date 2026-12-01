"""Transfer a center measured in offline logs to new plans, with visual rather than ID lookup."""
import json
import numpy as np
import torch
from method_pilot import HERE, SEEDS, model_for
from single_center import data
from witness_switch import pair_metrics


@torch.inference_mode()
def run():
    m=model_for("pusht",2).eval()
    ids,_,old_z,old_y,old_a,_,old_p=data(m)
    new_ids,dist,z,y,a,_,p=data(m,True)
    assert set(new_ids).issubset(ids) and len(set(ids))==len(ids)
    # Use the actual image available to the planner. No pose ID enters retrieval.
    distance=torch.cdist(z[:,0],old_z[:,0])
    nearest=distance.argmin(1)
    other=distance.clone()
    other[torch.from_numpy(new_ids[:,None]==ids[None])]=torch.inf
    different=other.argmin(1)
    true=torch.tensor([np.flatnonzero(ids==i).item() for i in new_ids])
    # Strictly unobserved-start comparison removes every test pose from the reference bank.
    transfer=distance.clone()
    transfer[:,np.isin(ids,new_ids)]=torch.inf
    fresh=transfer.argmin(1)
    residual=old_y-old_p
    out={"ids":new_ids.tolist(),"bank":ids.tolist(),"matched":(nearest==true).tolist(),"arms":{},"one":{}}
    def score(delta):
        cost=(p[:,:,None]+delta[:,:,None]-y[:,None]).square().mean(-1)
        return pair_metrics(cost.numpy(),dist)
    out["arms"]["native"]=score(torch.zeros_like(p[:,:1]))
    for name,sel in (("visual",nearest),("known_pose",true),("incorrect",different),("unseen",fresh)):
        cohort=residual[sel]
        out["arms"][name]=score(cohort.mean(1,keepdim=True))
        if name in ("visual","unseen"):
            # Ordinary local correction uses the residual of the nearest previously executed action.
            action_d=torch.cdist(a,old_a[sel])
            weights=(-action_d.square()/action_d.square().mean((1,2),keepdim=True).clamp_min(1e-12)).softmax(2)
            if name=="unseen":
                out["arms"]["action_weighted_unseen"]=score(weights@cohort)
                continue
            out["arms"]["action_weighted"]=score(weights@cohort)
            out["arms"]["retrieved_endpoints"]=score(weights@old_y[sel]-p)
            out["arms"]["shuffled_actions"]=score(weights@cohort.roll(1,1))
            j=action_d.argmin(2)
            out["arms"]["nearest_action"]=score(cohort[torch.arange(len(j))[:,None],j])
            out["arms"]["unaligned"]=score((old_y[sel].mean(1,keepdim=True)-p.mean(1,keepdim=True)))
            for seed in SEEDS:
                which=torch.randint(cohort.shape[1],(len(ids),),generator=torch.Generator().manual_seed(seed))
                out["one"][str(seed)]=score(cohort[torch.arange(len(sel)),which[sel]][:,None])
    (HERE/"stored-center-pusht.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
