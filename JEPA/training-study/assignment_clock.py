"""Compare factual rollout correspondence against an action-blind clock on calibration episodes."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,SEEDS
from trace_offset import assemble
from trajectory_assignment import penalties


@torch.no_grad()
def run(task):
    model,z,u,ids,H,E,F,R=assemble(task)
    target=z[:,1:].double()
    predicted=target-R
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    data={}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,cal=groups[order[:80]].flatten(),groups[order[80:]].flatten()
        shift=(target[train]-z[train,:1]).mean(0)
        clock=z[cal,:1]+shift
        # Zero action in normalized coordinates is the training-set mean action.
        no_action=model.action_encoder(torch.zeros_like(u[cal]))
        timestamps=z[cal,:1]
        for j in range(3):
            timestamps=torch.cat((timestamps,model.predict(timestamps,no_action[:,:j+1])[:,-1:]),1)
        samples={"native":predicted[cal],"clock":clock,"mean_action":timestamps[:,1:].double()}
        obs={}
        for key,p in samples.items():
            val,pair=penalties(p,target[cal])
            obs[key]={"all_satisfied":int((val.amax(1)<=1e-8).sum()),"total":len(cal),
                      "pair_satisfied_cycle_violated":int(((val.amax(1)>1e-8)&(val[:,pair].amax(1)<=1e-8)).sum())}
        data[str(seed)]={"cal":ids[order[80:]].tolist(),"observations":obs}
    (HERE/f"assignment-clock-{task}.json").write_text(json.dumps(data,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
