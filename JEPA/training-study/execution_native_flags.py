"""Verify the 25-step success labels with native termination enabled for each branch."""
import json
import sys
import numpy as np
import torch
from execution_forks import HERE,ROOT,environment,reset


def run(task):
    torch.set_num_threads(1)
    env,push=environment(task)
    try:
        for mode,src in (("search-a","factual-support"),("search-b","prospective")):
            folder=ROOT/src/task
            with np.load(folder/"observations.npz") as f:d=dict(f)
            plans=np.stack((d["actions"],np.load(folder/"cem-actions.npy")),1)
            rows=[]
            for i,pair in enumerate(plans):
                ticks=[]
                for plan in pair:
                    reset(task,env,push,d,i,911+i)
                    if task=="reacher":env.set_target_qpos(d["qpos"][2*i+1].copy())
                    tick=None
                    for t,a in enumerate(plan,1):
                        _,_,terminated,truncated,_=env.step(a.astype(float))
                        assert not truncated
                        if terminated:
                            tick=t
                            break
                    ticks.append(tick)
                rows.append(dict(q=i,episode=int(d["eps"][i]),original=ticks[0],searched=ticks[1]))
            old=json.loads((HERE/f"execution-diagnosis-{task}-{mode}.json").read_text())["archive"]
            differences=[r["q"] for r,o in zip(rows,old,strict=True) if
                [r["original"] is not None,r["searched"] is not None]!=o.get("geometric_pair",[o["simulated_original"],o["searched_hit"]])]
            (HERE/f"execution-flags-{task}-{mode}.json").write_text(json.dumps(dict(differences=differences,rows=rows)))
            print(task,mode,"native/geometric differences",differences,flush=True)
    finally:env.close()


if __name__=="__main__":run(sys.argv[1])
