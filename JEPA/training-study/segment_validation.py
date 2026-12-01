"""Fixed external TwoRoom replication, 48 previously unused episodes and independently drawn controls."""
import json
import numpy as np
import torch
from choice_branches import build
from choice_boundary import run
from method_pilot import HERE, ROOT
from data import read
from physics import environment


def verify_replay():
    with np.load(HERE/"segment-validation-source-tworooms.npz") as f:
        actions,states,ids=f["actions"],f["proprio"],f["eps"]
    env,_=environment("tworooms")
    errors=[]
    try:
        for j,acts in enumerate(actions):
            env.reset(seed=911+j)
            env._set_state(states[2*j].copy())
            env._set_goal_state(states[2*j+1].copy())
            for act in acts:
                env.step(act.astype(np.float64))
            errors.append(float(np.linalg.norm(env.agent_position.numpy()-states[2*j+1])))
    finally:
        env.close()
    assert max(errors)<1e-4
    (HERE/"segment-validation-replay.json").write_text(json.dumps({"ids":ids.tolist(),"pixels_error":errors},allow_nan=False))


def main():
    task="tworooms"
    source=HERE/f"segment-validation-source-{task}.npz"
    if not source.exists():
        used=json.loads((HERE/f"choice-boundary-{task}.json").read_bytes())
        excluded=set(used["train"]+used["ids"]["A"]+used["ids"]["B"]+used["native"]["plans"]["groups"])
        cold=json.loads((HERE/"choice-pixels-tworooms-117-48.json").read_bytes())
        excluded.update(cold["train"]+cold["test"]+cold["plans"])
        def choose(lengths):
            candidates=[i for i in range(1024,len(lengths)) if lengths[i]>=26 and i not in excluded]
            return np.random.default_rng(837901).choice(candidates,48,replace=False)
        _,actions,_,_,ids,idx,states=read(task,episode_selector=choose,episode_limit=1536)
        assert len(set(ids))==48 and not excluded.intersection(ids)
        scale=json.loads((ROOT/task/"scale.json").read_bytes())
        np.savez_compressed(source,actions=actions,eps=ids,idx=idx,mean=scale["mean"],sd=scale["sd"],**states)
    if not (HERE/f"segment-validation-branches-{task}.npz").exists():
        build(task,confirmation=True)
    verify_replay()
    run(task,segment="segment-validation")


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
