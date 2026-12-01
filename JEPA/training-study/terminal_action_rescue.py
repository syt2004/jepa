"""Fix decisions identified by a real-midpoint intervention before paired dynamics training."""
import json
import sys
from itertools import combinations

import numpy as np
import torch

from forecast_rotation import branch, training_data
from method_pilot import HERE, model_for
from motion_train import choose
from sparse_rollout_cached import decode, loss as full_loss
from terminal_blend import loss as correction_loss
from trace_offset import test_sets


SEEDS = (2467, 4613, 7817, 9811)
MODES = ("full","fair","blend","gap")


def fair_loss(m,z,raw,permutation):
    n = len(z)
    assert n==16
    ac = m.action_encoder(raw)
    prefix,cache = decode(m,z[:,:2],ac[:,:2])
    both,rolled,observed = permutation.split((4,9,3))
    obs = torch.cat((both,observed))
    mid = torch.cat((both,rolled))
    rows = torch.cat((obs,mid))
    inputs = torch.cat((z[obs,2],prefix[mid,1]))
    pred,_ = decode(m,inputs[:,None],ac[rows,2:3],2,cache,rows)
    err = (pred[:,0]-z[rows,3]).square().mean(1)
    a,b,c,d = err.split((4,3,4,9))
    end = (.25*a.sum()+b.sum()+.75*c.sum()+d.sum())/n
    return (prefix-z[:,1:3]).square().mean()*2/3+end*4/3


@torch.no_grad()
def costs(m,panel,observed=False):
    _,h,pre,options,y,_ = panel
    mid = h[:,2] if observed else m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    p = branch(m,h,pre,options,mid)
    return (p.double()[:,:,None]-y[:,None]).square().mean(-1).numpy()


def intervention(panel,rolled,teacher):
    dist = panel[-1]
    k = dist.shape[1]
    a,b,g = np.array([(a,b,g) for a,b in combinations(range(k),2)
                      for g in range(k) if g not in (a,b)]).T
    physical = dist[:,a,g]-dist[:,b,g]
    valid = np.abs(physical)>.01*np.ptp(dist,axis=(1,2))[:,None]
    def margins(cost):
        return np.sign(physical)*(cost[:,a,g]-cost[:,b,g])
    initial = margins(rolled)
    real = margins(teacher)
    masks = {"rescue":valid&(initial<0)&(real>0),
             "stable":valid&(initial>0)&(real>0), "all":valid}
    initial_units = np.mean(np.abs(margins(rolled)),axis=1,keepdims=True).clip(1e-12)
    def measure(cost):
        s = margins(cost)
        metrics = {}
        for name,mask in masks.items():
            metrics[name] = {"trials":mask.sum(1).tolist(),
                             "correct":(((1+np.sign(s))/2)*mask).sum(1).tolist(),
                             "margin_change":(((s-initial)/initial_units)*mask).sum(1).tolist()}
        got,best = choose(cost,dist,True)
        metrics["regret"] = (got-best).mean(1).tolist()
        return metrics
    return measure


def run(task,single_only=False,planning=False):
    panels = test_sets(task,set())
    panels = {k:panels[k] for k in ("shared","natural")}
    held = set().union(*(v[0] for v in panels.values()))
    if planning:
        from transition_plans import plans, rank
        prepared = plans(task)
        plan_data = json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
        held.update(plan_data["groups"])
        def assess_plan(model):
            pred = rank(task,model.action_encoder,model.predict,prepared=prepared)
            assert pred["groups"]==plan_data["groups"]
            c = np.asarray(pred["cost"])
            result = {}
            for name in ("error","success"):
                physical = np.asarray(plan_data[name])
                mask = c==c.min(1,keepdims=True)
                result[name] = ((mask*physical).sum(1)/mask.sum(1)).tolist()
            return result
    ids,z,u = training_data(task,held)
    assert not set(ids)&held
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    for part in (m.action_encoder,m.predictor,m.pred_proj):
        part.requires_grad_(True)
    params = [p for p in m.parameters() if p.requires_grad]
    original = [p.detach().clone() for p in params]
    targets,base = {},{}
    if planning:
        base["plan"] = assess_plan(m)
    else:
        for k,panel in panels.items():
            c,t = costs(m,panel),costs(m,panel,True)
            targets[k] = intervention(panel,c,t)
            base[k] = targets[k](c)
    modes = (*MODES,"single") if planning else ("single",) if single_only else MODES
    records = {k:[] for k in modes}
    for seed in SEEDS:
        for mode in modes:
            with torch.no_grad():
                for p,initial in zip(params,original):
                    p.copy_(initial)
            opt = torch.optim.AdamW(params,lr=1e-5,weight_decay=.001)
            rng = torch.Generator().manual_seed(seed)
            pool = torch.randperm(len(z),generator=rng)[:64]
            for _ in range(32):
                ix = pool[torch.randperm(len(pool),generator=rng)[:16]]
                tt = torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                x,raw = z[ix[:,None],tt],u[ix[:,None],tt[:,:3]]
                subset = torch.randperm(16,generator=rng)
                if mode=="single":
                    objective = 2*(m.predict(x[:,:3],m.action_encoder(raw))-x[:,1:]).square().mean()
                elif mode=="full":
                    objective = full_loss(m,x,raw,subset,"full")
                elif mode=="fair":
                    objective = fair_loss(m,x,raw,subset)
                else:
                    objective = correction_loss(m,x,raw,subset[:2],mode)
                opt.zero_grad()
                (objective/2).backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            score = assess_plan(m) if planning else {k:targets[k](costs(m,p)) for k,p in panels.items()}
            records[mode].append(score)
        print(task,seed,flush=True)
    result = dict(seeds=SEEDS,train_pool=ids.tolist(),starts={k:v[0] for k,v in panels.items()},
                  baseline=base,rows=records)
    prefix = "terminal-action-single" if single_only else "terminal-action-rescue"
    if planning:
        prefix = "terminal-action-plan"
        result["starts"] = plan_data["groups"]
    (HERE/f"{prefix}-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if not s.startswith("--")):
        run(task,"--single" in sys.argv,"--planning" in sys.argv)
