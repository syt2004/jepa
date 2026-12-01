"""Exchange absolute and relative endpoint predictions between paired readouts."""
import json
import sys
import torch
from balanced_response import alternative, center
from method_pilot import HERE, SEEDS
from motion_train import choose
from trace_offset import assemble, test_sets
from transport_offset import exact_fits, inherited


@torch.no_grad()
def run(task):
    model, x, u, ids, H, E, F, R = assemble(task)
    head = model.pred_proj.net[-1]
    initial = head.weight.clone()
    T = inherited(model.predict, x, model.action_encoder(u), head(F.float())).double()
    sources = test_sets(task, set(ids))
    windows = torch.arange(len(ids)*3).reshape(-1, 3)
    out = {}
    for seed in SEEDS:
        split = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
        weights = exact_fits(H,E,F,R,T,windows[split[:80]].flatten(),windows[split[80:]].flatten())
        row = {}
        for tag,(groups,pre,prev,actions,end,dist) in sources.items():
            forecasts = {}
            for arm in ("ordinary","inherited"):
                head.weight.copy_(initial+weights[arm][-1].T.float())
                mid = model.predict(pre[:,:2],model.action_encoder(prev))[:,-1:]
                features = alternative(model,torch.cat([pre[:,:2],mid],1),prev,actions)
                forecasts[arm] = head(features.float()).double()
            result = {}
            for pos, first in forecasts.items():
                for shape, second in forecasts.items():
                    forecast = first.mean(1,keepdim=True)+center(second)
                    cost = (forecast[:,:,None]-end[:,None].double()).square().mean(-1).numpy()
                    got,best = choose(cost,dist,True)
                    result[f"{pos}/{shape}"] = (got-best).mean(1).tolist()
            centered = {k:center(v) for k,v in forecasts.items()}
            norm = {k:v.norm(dim=(1,2),keepdim=True) for k,v in centered.items()}
            assert all(torch.all(n>1e-12) for n in norm.values())
            scale_swap = {}
            for orientation, relative in centered.items():
                for length,magnitude in norm.items():
                    # Hold the center at the ordinary forecast. Only response
                    # magnitude and the normalized configuration are exchanged.
                    displacement = (magnitude/norm[orientation])*relative
                    forecast = forecasts["ordinary"].mean(1,keepdim=True)+displacement
                    cost = (forecast[:,:,None]-end[:,None].double()).square().mean(-1).numpy()
                    got,best = choose(cost,dist,True)
                    scale_swap[f"{orientation}/{length}"] = {
                        "regret":(got-best).mean(1).tolist(),
                        "effect":(displacement-center(end.double())).square().sum((1,2)).tolist()}
            row[tag] = {"ids":groups,"regret":result,"scale_swap":scale_swap}
        out[str(seed)] = row
        head.weight.copy_(initial)
    (HERE/f"offset-decision-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1])
