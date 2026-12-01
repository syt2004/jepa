"""Add just one archived solver proposal to a menu of unchanged dataset action sequences."""
import json
import sys
import numpy as np
import torch
from execution_forks import HERE,ROOT,model_for,environment,reset
from execution_fork_scores import forecasts,load


@torch.inference_mode()
def run(task,mode,holdout=False):
    src=ROOT/("factual-support" if mode=="search-a" else "prospective")/task
    with np.load(src/"observations.npz") as f:obs=dict(f)
    with np.load(ROOT/task/"observations.npz") as f:
        donors=f["actions"];episodes=f["eps"]
    d=load(task,mode)
    model=model_for(task,donors.shape[-1]).eval()
    searched=np.load(src/"cem-actions.npy")
    rng=np.random.default_rng(401395)
    menus=[];ids=[]
    for i,own in enumerate(obs["actions"]):
        ok=episodes//101!=obs["eps"][i]//101 if task=="pusht" else episodes!=obs["eps"][i]
        pool=np.flatnonzero(ok)
        delta=(((donors[pool]-own)/obs["sd"])**2).mean(axis=(1,2))
        close=pool[np.argsort(delta,kind="stable")[:6]]
        others=rng.choice(np.setdiff1d(pool,close),6,replace=False)
        which=np.r_[close,others]
        menus.append(np.concatenate((own[None],donors[which],searched[i:i+1])))
        ids.append(episodes[which])
    controls=np.stack(menus)
    d["controls"]=((controls-obs["mean"])/obs["sd"]).astype(np.float32)
    final=forecasts(model,d)[:,:,-1]
    costs=np.square(final-d["goal"][:,None]).sum(-1)
    env,push=environment(task)
    def execute(i,which):
        reset(task,env,push,obs,i,911+i)
        if task=="reacher":env.set_target_qpos(obs["qpos"][2*i+1].copy())
        for t,a in enumerate(menus[i][which],1):
            _,_,term,trunc,_=env.step(a.astype(float))
            assert not trunc
            if term:return t
        return None
    results=[]
    base_file=HERE/f"execution-expansion-{task}-{mode}.json"
    old=json.loads(base_file.read_text()) if holdout else None
    held=np.random.default_rng(902715).integers(1,13,size=len(costs))
    try:
        for i,cost in enumerate(costs):
            assert np.isfinite(cost).all()
            # Fixed random tie order, independent of the controls and outcomes.
            order=rng.permutation(len(cost))
            original=order[order!=len(cost)-1]
            a=original[np.argmin(cost[original])];b=order[np.argmin(cost[order])]
            assert a==b or b==len(cost)-1
            if holdout:
                prior=old[i]
                assert (a,b)==(prior["natural_plan"],prior["expanded_plan"])
                cache={int(a):prior["natural_tick"],int(b):prior["expanded_tick"]}
                small=original[original!=held[i]]
                counter=order[order!=held[i]]
                choices=[small[np.argmin(cost[small])],a,counter[np.argmin(cost[counter])]]
                for choice in choices:
                    if choice not in cache:cache[choice]=execute(i,choice)
                results.append(dict(episode=prior["episode"],q=i,held=int(held[i]),plans=list(map(int,choices)),
                    ticks=[cache[k] for k in choices]))
                continue
            x=execute(i,a);y=x if a==b else execute(i,b)
            results.append(dict(q=i,episode=int(d["episode"][i]),donor_episodes=ids[i].tolist(),natural_plan=int(a),
                expanded_plan=int(b),natural_tick=x,expanded_tick=y,
                natural_cost=float(cost[a]),expanded_cost=float(cost[b]),witness_cost=float(cost[0])))
    finally:env.close()
    if holdout:
        (HERE/f"execution-matched-menu-{task}-{mode}.json").write_text(json.dumps(results,allow_nan=False))
        print(task,mode,[sum(r["ticks"][k] is not None for r in results) for k in range(3)],flush=True)
        return
    base_file.write_text(json.dumps(results,allow_nan=False))
    print(task,mode,len(results),sum(r["natural_tick"] is not None for r in results),
        sum(r["expanded_tick"] is not None for r in results),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2);run(*sys.argv[1:3],holdout="--hold-one-out" in sys.argv)
