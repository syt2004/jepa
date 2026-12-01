"""Learn where the predictor places an actually achieved visual goal, using factual endpoints only."""
import torch
from witness_switch import pair_metrics


def goal_coordinate_scores(x0, y, p, tr, cal, tests, regression):
    residual = y-p
    result = {name:{} for name,*_ in tests}
    for mode in ("achieved","goal_only","wrong_training_goal"):
        start=x0 if mode!="goal_only" else torch.zeros_like(x0)
        target_img=y.clone()
        if mode=="wrong_training_goal":
            for part in (tr,cal):
                target_img[part]=target_img[part].roll(1,0)
        def normalize(v, ref):
            return (v-ref[tr].mean(0))/(ref[tr].std(0).clamp_min(1e-5)*ref.shape[-1]**.5)
        def design(s,g):
            s=s if mode!="goal_only" else torch.zeros_like(s)
            return torch.cat([normalize(s,x0),normalize(g,y)],-1)
        x=design(start,target_img)
        query=[design(s[:,None].expand_as(g),g) for _,s,g,_,_ in tests]
        shifts=regression(x,residual,tr,cal,residual[cal],query)
        for (name,_,g,q,dist),c in zip(tests,shifts,strict=True):
            cost=(q[:,:,None]-(g-c)[:,None]).square().mean(-1)
            result[name][mode]=pair_metrics(cost.numpy(),dist)
            if mode=="achieved":
                cost=(q[:,:,None]-(g-c.roll(1,1))[:,None]).square().mean(-1)
                result[name]["wrong_test_goal"]=pair_metrics(cost.numpy(),dist)
    return result
