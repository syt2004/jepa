"""Use only intact action sequences from other log episodes, scoring by native termination."""
import json
import sys
import numpy as np
import torch
from execution_forks import HERE,environment,reset,queries,model_for
from execution_fork_scores import load,forecasts


def run(task):
    torch.set_num_threads(2)
    obs,actions,sources=queries(task,"bank")
    d=load(task,"bank")
    np.testing.assert_array_equal(sources,d["source"])
    model=model_for(task,actions.shape[-1]).eval()
    native_cost=np.square(forecasts(model,d)-d["goal"][:,None,None]).sum(-1)
    view_cost=np.square(d["sim_z"]-d["goal"][:,None,None]).sum(-1)
    env,push=environment(task)
    rows=[]
    try:
        for i,plans in enumerate(actions):
            ticks=[]
            for plan in plans:
                reset(task,env,push,obs,i,34209+i)
                if task=="reacher":env.set_target_qpos(obs["qpos"][2*i+1].copy())
                tick=0
                for j,a in enumerate(plan,1):
                    _,_,term,trunc,_=env.step(a.astype(float))
                    assert not trunc
                    if term:
                        tick=j
                        break
                ticks.append(tick)
            hit=np.array(ticks[1:])>0
            def choose(cost):
                s=cost[1:]
                return float(hit[s==s.min()].mean())
            rows.append(dict(episode=int(d["episode"][i]),q=i,source=sources[i].tolist(),native_ticks=ticks,
                available=bool(hit.any()),selected=choose(native_cost[i,:,-1]),any5=choose(native_cost[i].min(1)),
                viewed=choose(view_cost[i,:,-1]),view_any5=choose(view_cost[i].min(1))))
    finally:env.close()
    (HERE/f"execution-natural-only-{task}.json").write_text(json.dumps(rows,allow_nan=False))
    print(task,len(rows),{k:sum(x[k] for x in rows) for k in ("available","selected","any5","viewed","view_any5")})


if __name__=="__main__":run(sys.argv[1])
