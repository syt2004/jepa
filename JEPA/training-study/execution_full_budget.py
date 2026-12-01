"""Cold-start CEM, two original 25-control planning intervals, and a factual witness."""
import json
import sys
import numpy as np
import torch
from execution_forks import ROOT,HERE,model_for,environment,reset,encode
from loss import forecast


@torch.inference_mode()
def run(task,n):
    torch.set_num_threads(2)
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:d=dict(f)
    model=model_for(task,d["actions"].shape[-1]).eval()
    env,push=environment(task)
    path=HERE/f"execution-50-{task}.json"
    rows=json.loads(path.read_text()) if path.exists() else []
    def start(i):
        reset(task,env,push,d,i,911+i)
        if task=="reacher":env.set_target_qpos(d["qpos"][2*i+1].copy())
        return encode(model,[env.render()])[0]
    def execute(actions):
        for j,a in enumerate(actions,1):
            _,_,term,trunc,_=env.step(a.astype(float))
            assert not trunc
            if term:return j
        return None
    try:
        for i in range(len(rows),n):
            z=start(i);g=torch.from_numpy(d["goal"][i])
            logged=d["actions"][i]
            witness_tick=execute(logged)
            h=start(i)
            torch.testing.assert_close(h,z,rtol=0,atol=0)
            gen=torch.Generator().manual_seed(42+i)
            u=torch.tensor((logged-d["mean"])/d["sd"],dtype=torch.float32).reshape(1,5,-1)
            def cost(h,a):
                return (forecast(model,h.view(1,1,-1).expand(len(a),1,-1),a)-g).square().sum(-1)
            witness_cost=cost(h,u).item()
            row=dict(q=i,episode=int(d["eps"][i]),witness_tick=witness_tick,witness_cost=witness_cost)
            for stage in range(2):
                mean=torch.zeros_like(u[0]);std=torch.ones_like(mean)
                for _ in range(30):
                    a=torch.randn(300,*mean.shape,generator=gen)*std+mean
                    a[0]=mean
                    elite=a[cost(h,a).topk(30,largest=False).indices]
                    mean,std=elite.mean(0),elite.std(0)
                if stage==0:row["first_cem_cost"]=cost(h,mean[None]).item()
                raw=mean.numpy().reshape(logged.shape)*d["sd"]+d["mean"]
                tick=execute(raw)
                if tick is not None:
                    row["cem_tick"]=stage*25+tick
                    break
                if stage==0:h=encode(model,[env.render()])[0]
            else:row["cem_tick"]=None
            rows.append(row)
            path.write_text(json.dumps(rows,allow_nan=False))
            if (i+1)%4==0:print(task,i+1,sum(v["cem_tick"] is not None for v in rows),flush=True)
    finally:env.close()


if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]))
