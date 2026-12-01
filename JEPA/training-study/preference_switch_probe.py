"""Compare label swaps on identical image triples and unseen counterfactual actions."""
from itertools import combinations
import json
import sys

import numpy as np
import torch
from torch.nn.functional import softplus

from action_interaction import grid, shared
from hindsight_ruler import metrics
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from task_units import FIELD, native


def training_data(task):
    path = ROOT / "timing" / task / "observations.npz"
    z, _, ids = panel(task, path)
    n, k = z.shape[:2]
    with np.load(path) as data:
        states = native(task, data[FIELD[task]][2*n:8*n]).reshape(n,k,-1)
    rows, costs = [], []
    for ep in range(n):
        for go in (ep, (ep+1) % n):
            dist = metrics(task, states[ep:ep+1], states[go:go+1])
            for i,j in combinations(range(k),2):
                for g in range(k):
                    if ep == go and g in (i,j):
                        continue
                    rows.append((ep*k+i,ep*k+j,go*k+g))
                    costs.append([dist[m][0,j,g]-dist[m][0,i,g] for m in ("first","second","task")])
    return ids,z.flatten(0,1).float(),np.array(rows),np.array(costs)


def fit(z, rows, signs):
    i,j,g = torch.from_numpy(rows.T.copy())
    left,right = z[i]-z[g],z[j]-z[g]
    scale = (left.square().mean(1)-right.square().mean(1)).abs().median().clamp_min(1e-7)
    target = torch.from_numpy(signs.copy()).float()
    transform = torch.nn.Parameter(torch.eye(z.shape[-1]))
    opt = torch.optim.Adam([transform],lr=.0005)
    for _ in range(36):
        margin = ((right@transform.T).square().mean(1)-(left@transform.T).square().mean(1))/scale
        loss = softplus(-target*margin).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return transform.detach().double()


def run(task):
    train_ids,z,rows,costs = training_data(task)
    ids,pre,prev,act,y,_ = shared(task)
    assert not set(ids)&set(train_ids.tolist())
    records = json.loads((HERE/f"hindsight-ruler-{task}.json").read_bytes())
    assert ids == records["ids"]
    states = np.asarray(records["current"])[:,1:]
    d = metrics(task,states,states)
    i,j,g = np.array([(i,j,g) for i,j in combinations(range(8),2) for g in range(8) if g not in (i,j)]).T
    truth = np.stack([d[m][:,j,g]-d[m][:,i,g] for m in ("first","second","task")])
    conflict = (np.abs(truth[:2]).min(0)>.1)&(truth[0]*truth[1]<0)
    normal = np.abs(truth[2])>.1
    eligible = np.flatnonzero((np.abs(costs[:,:2]).min(1)>.1)&(np.abs(costs[:,2])>.01))
    informative = eligible[np.prod(costs[eligible,:2],axis=1)<0]
    budget = min(128,len(informative))
    if budget == 0:
        raise ValueError(f"No training conflicts for {task}")
    model = model_for(task,act.shape[-1]//5).eval()
    p = grid(model,pre,prev,act,False)
    out = {"training_conflicts":len(informative),"eligible":len(eligible),"budget":budget,
           "training_ids":train_ids.tolist(),"test_ids":ids,"test_conflicts":int(conflict.sum()),"test_original":int(normal.sum()),"counts":{}}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for tag,pool in (("conflict",informative),("random",eligible)):
            sample = rng.choice(pool,budget,replace=False)
            score = {"count":int((costs[sample,0]*costs[sample,1]<0).sum())}
            for mode,src in (("images",y),("rollout",p)):
                score[mode]={}
            for m in range(3):
                T = fit(z,rows[sample],np.sign(costs[sample,m]))
                for mode,src in (("images",y),("rollout",p)):
                    distances = torch.cdist(src@T.T,y@T.T).square().numpy()
                    pick = np.sign(distances[:,j,g]-distances[:,i,g])
                    if m<2:
                        score[mode][str(m)]=((pick==np.sign(truth[m]))&conflict).sum(1).tolist()
                    else:
                        score[mode]["original"]=((pick==np.sign(truth[m]))&normal).sum(1).tolist()
            out["counts"].setdefault(tag,[]).append(score)
    def totals(tag,mode,indices):
        return np.mean([[out["counts"][tag][k][mode][t] for t in indices] for k in range(len(SEEDS))],axis=(0,1))
    w=np.random.default_rng(88076).multinomial(len(ids),np.full(len(ids),1/len(ids)),5000)
    out["summary"]={}
    for mode in ("images","rollout"):
        for name,keys,mask in (("swapped",("0","1"),conflict),("original",("original",),normal)):
            den=mask.sum(1)
            a,b=[totals(tag,mode,keys) for tag in ("conflict","random")]
            support=(w@den)>0
            diff=100*(w[support]@(a-b))/(w[support]@den)
            out["summary"][mode+"_"+name]=[float(v) for v in
                (100*a.sum()/den.sum(),100*b.sum()/den.sum(),*np.quantile(diff,[.025,.975]))]
    (HERE/f"preference-switch-probe-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,budget,out["summary"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
