"""Hold the six futures, goals and physical labels fixed; vary how many prefix states are imagined."""
import json
import sys
from itertools import combinations
import numpy as np
import torch
from method_pilot import HERE,model_for


@torch.inference_mode()
def run(task,depth):
    family="choice-branches" if depth==2 else f"choice-depth{depth}"
    with np.load(HERE/f"{family}-{task}.npz") as f:
        z,raw,branches,goals=(torch.from_numpy(f[k]) for k in ("pre","prefix","branches","end"))
        dist,ids=f["dist"],f["ids"].tolist()
    m=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    a=m.action_encoder(raw)
    act=m.action_encoder(branches)
    n,k=act.shape[:2]
    aa=torch.cat([a[:,-2:,][:,None].expand(n,k,2,-1),act[:,:,None]],2).flatten(0,1)
    def read(h):
        h=h[:,-3:][:,None].expand(n,k,3,-1).flatten(0,1)
        return torch.cat([m.predict(x,u)[:,-1] for x,u in zip(h.split(48),aa.split(48))]).reshape(n,k,-1)
    preds={}
    for steps in range(depth+1):
        path=z[:,:depth-steps+1]
        for t in range(depth-steps,depth):
            next_z=m.predict(path[:,-3:],a[:,max(t-2,0):t+1])[:,-1:]
            path=torch.cat([path,next_z],1)
        preds[str(steps)]=read(path)
    preds["repair_last"]=read(torch.cat([path[:,:-1],z[:,-1:]],1))
    preds["repair_earlier"]=read(torch.cat([z[:,:-1],path[:,-1:]],1))
    preds["real_endpoints"]=goals
    i,j,g=np.array([(i,j,g) for i,j in combinations(range(k),2) for g in range(k) if g not in (i,j)]).T
    gap=dist[:,i,g]-dist[:,j,g]
    keep=np.abs(gap)>.01
    labels=np.sign(gap)
    scores={}
    raw_scores={}
    best=np.where(np.eye(k,dtype=bool)[None],np.inf,dist).min(1)
    for key,p in preds.items():
        cost=(p[:,:,None]-goals[:,None]).square().mean(-1).numpy()
        sign=np.sign(cost[:,i,g]-cost[:,j,g])
        raw_scores[key]=sign
        accuracy=(1+sign*labels)*.5
        choice=np.where(np.eye(k,dtype=bool)[None],np.inf,cost).argmin(1)
        realized=np.take_along_axis(dist,choice[:,None],axis=1)[:,0]
        scores[key]={"hit":(accuracy*keep).sum(1).tolist(),
                     "regret":((1-accuracy)*keep*np.abs(gap)).sum(1).tolist(),
                     "top_regret":(realized-best).mean(1).tolist()}
    for key,sign in raw_scores.items():
        scores[key]["agree_with_clean"]=(((1+sign*raw_scores["0"])*.5)*keep).sum(1).tolist()
    out={"ids":ids,"eligible":keep.sum(1).tolist(),"scores":scores}
    (HERE/f"choice-horizon{depth}-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],int(sys.argv[2]))
