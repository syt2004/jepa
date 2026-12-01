"""Change only the requested goal on a common successful prefix and cross-replay the outputs."""
import sys

import numpy as np
import torch

from action_bounds import hash_file, optimize
from alias_start import OUT, dump, load
from data import read
from gradient_conflict import first
from loss import forecast
from path_margin_report import describe, weights
from physics import environment
from prospective import model_for
from suffix_search import group
from task_units import FIELD
from time_warning import TASKS


SEEDS = (612817, 959341)
ROOT = OUT.parent


def unused(task):
    used = set()
    for name in ("observations.npz", "test.npz", "fresh.npz", "input.npz"):
        for f in ROOT.rglob(name):
            if task not in f.parts and f.parent.name != "repeat-" + task:
                continue
            with np.load(f) as z:
                used.update(z["eps"].tolist())
    excluded = set()
    for stem in ("value-", "repeat-"):
        for r in load(OUT/(stem+task)/"forecast.json"):
            excluded.add(r["group"])
    def select(lengths):
        rng = np.random.default_rng(432991)
        ids = np.arange(len(lengths))
        good = (lengths>=26) & ~np.isin(ids,list(used)) & ~np.isin(group(task,ids),list(excluded))
        groups = group(task, ids)
        sample = rng.choice(np.unique(groups[good]),24,replace=False)
        return np.array([rng.choice(ids[good & (groups==g)]) for g in sample])
    return select


def target_pack(p, task, goal):
    view = dict(p)
    view[FIELD[task]] = p["physical"][:,[0,goal+1]].reshape(-1,p["physical"].shape[-1])
    return view


@torch.inference_mode()
def prepare(task):
    torch.set_num_threads(1)
    d = OUT/("dual-"+task)
    d.mkdir(exist_ok=True)
    assert not (d/"seal.json").exists()
    frames,actions,_,_,eps,_,states = read(task, episode_selector=unused(task),episode_limit=1024,anchor_frames=True)
    with np.load(ROOT/"factual-support"/task/"observations.npz") as z:
        bank,mean,sd = z["actions"],z["mean"],z["sd"]
    n = len(eps)
    physical = states[FIELD[task]][2*n:8*n].reshape(n,6,-1)[:,[0,2,4]]
    model = model_for(task,len(sd))
    codes = []
    for batch in np.array_split(frames[:,[0,2,4]],8):
        x = torch.from_numpy(batch).permute(0,1,4,2,3).float()/255
        x = (x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
        codes.append(model.encode({"pixels":x})["emb"].numpy())
    codes = np.concatenate(codes)
    p = dict(start=codes[:,0],goals=codes[:,1:],physical=physical,mean=mean,sd=sd,eps=eps)
    if task in ("cube","reacher"):
        p["qvel"] = states["qvel"][:2*n]
    np.testing.assert_allclose(physical[:,0],states[FIELD[task]][:2*n:2])
    env,push = environment(task)
    views = [target_pack(p,task,g) for g in (0,1)]
    rows,plans = [],[]
    rng = np.random.default_rng(562243)
    for q,base in enumerate(actions):
        times = [first(task,env,push,v,q,base) for v in views]
        r = dict(q=q,episode=int(eps[q]),group=int(group(task,eps[q])),direct=times)
        rows.append(r)
        k = max(times)
        if min(times)==0 or k>=25 or len(plans)>=12:
            continue
        ix = rng.choice(len(bank),16,replace=False)
        raw = np.repeat(base[None],16,axis=0)
        raw[:,k:] = bank[ix,k:]
        u = torch.tensor((raw-mean)/sd,dtype=torch.float32).reshape(16,5,-1)
        h = torch.from_numpy(p["start"][q]).reshape(1,1,-1).expand(16,-1,-1)
        z = forecast(model,h,u)
        c = (z[None]-torch.from_numpy(p["goals"][q])[:,None]).square().sum(-1).numpy().astype(float)
        # Entry (i,j) asks how strongly goal 0 prefers i and goal 1 prefers j.
        cut = np.minimum(c[0,None,:]-c[0,:,None],c[1,:,None]-c[1,None,:])
        np.fill_diagonal(cut,-np.inf)
        a,b = np.unravel_index(cut.argmax(),cut.shape)
        chosen = raw[[a,b]]
        np.testing.assert_equal([[first(task,env,push,v,q,u) for v in views] for u in chosen],[times,times])
        r.update(i=len(plans),cost=c[:,[a,b]].tolist(),donors=ix[[a,b]].tolist(),margin=float(cut[a,b]))
        plans.append(chosen)
    assert plans
    np.savez_compressed(d/"input.npz",**p)
    np.save(d/"actions.npy",plans)
    dump(d/"forecast.json",rows)
    dump(d/"seal.json",{f:hash_file(d/f) for f in ("input.npz","actions.npy","forecast.json")})
    print(task,len(rows),len(plans),sum(r.get("margin",0)>0 for r in rows),flush=True)


@torch.inference_mode()
def search(task, seed, shard):
    torch.set_num_threads(1)
    assert seed in SEEDS and all((OUT/("dual-"+t)/"seal.json").exists() for t in TASKS)
    d = OUT/("dual-"+task)
    assert all(hash_file(d/f)==h for f,h in load(d/"seal.json").items())
    with np.load(d/"input.npz") as z:
        p=dict(z)
    plans=np.load(d/"actions.npy")
    model=model_for(task,len(p["sd"]))
    env,push=environment(task)
    views=[target_pack(p,task,g) for g in (0,1)]
    rows=[r for r in load(d/"forecast.json") if "i" in r]
    for r in rows[shard::2]:
        i,q=r["i"],r["q"]
        f=d/f"search-{seed}-{i}.json"
        if f.exists():
            assert load(f)["episode"]==r["episode"]
            continue
        full,times=[],[]
        for g in (0,1):
            u=optimize(model,p,p["start"][q],p["goals"][q,g],plans[i],seed+q,False)
            full.append(u.tolist())
            times.append([[first(task,env,push,v,q,action) for action in u] for v in views])
        dump(f,dict(episode=r["episode"],times=times,actions=full))
    print(task,seed,shard,"complete",flush=True)


def summary(rows):
    w=weights(rows)
    w/=w.sum(axis=1,keepdims=True)
    def stat(x):
        return describe(w @ x.reshape(len(rows),-1).mean(1))
    y=(np.array([r["times"] for r in rows])>0).astype(float)
    c=np.array([r["cost"] for r in rows])
    v=np.sign(c[:,:,1]-c[:,:,0])
    gap=y[...,0]-y[...,1]  # episode, seed, target used for search, target used for execution
    diag=np.stack([gap[:,:,0,0],gap[:,:,1,1]],axis=-1)
    own=v[:,None,:]*diag/2
    borrowed=v[:,None,::-1]*diag/2
    diagonal_hits=np.stack([y[:,:,0,0],y[:,:,1,1]],axis=2)
    def execute(votes):
        share=(1+votes[:,None,:])/2
        return share*diagonal_hits[:,:,:,0]+(1-share)*diagonal_hits[:,:,:,1]
    own_success=execute(v)
    other_success=execute(v[:,::-1])
    random_success=diagonal_hits.mean(-1)
    np.testing.assert_allclose(own_success-random_success,own)
    np.testing.assert_allclose(own_success-other_success,own-borrowed)
    direction=(v[:,0]-v[:,1])[:,None]/4
    engine=direction*((gap[:,:,0,0]-gap[:,:,1,0])+(gap[:,:,0,1]-gap[:,:,1,1]))/2
    evaluator=direction*((gap[:,:,0,0]-gap[:,:,0,1])+(gap[:,:,1,0]-gap[:,:,1,1]))/2
    np.testing.assert_allclose((own-borrowed).mean(-1),engine+evaluator)
    target_effect=(y[:,:,0,0]+y[:,:,1,1]-y[:,:,0,1]-y[:,:,1,0])/2
    other_seed=diag[:,::-1,:]*diag/2
    common=y.mean(axis=-1)
    # Averaging over copying either physical output preserves the search-goal contrast.
    np.testing.assert_allclose((common[:,:,0,0]+common[:,:,1,1]-common[:,:,0,1]-common[:,:,1,0])/2,
                               target_effect.mean(-1))
    return dict(n=len(rows),reverse=int((v.prod(1)<0).sum()),wins=int((own>0).sum()),
                disagreements=int((diag!=0).sum()),physical_reversals=int((diag.prod(-1)<0).sum()),
                both_decisive=int((diag.prod(-1)!=0).sum()),random=stat(random_success),
                chosen=stat(own_success),borrowed=stat(other_success),
                oracle_gain=stat(abs(diag)/2),other_seed_winner_gain=stat(other_seed),
                own_search_goal_over_other=stat(target_effect),
                search_goal_effect_minus_choice_effect=stat(target_effect.mean(-1)-(own-borrowed).mean(-1)),
                vs_random=stat(own),vs_borrowed=stat(own-borrowed),search_effect=stat(engine),
                evaluation_effect=stat(evaluator),by_seed=[stat((own-borrowed)[:,j]) for j in (0,1)])


def report():
    rows=[]
    dirs=[OUT/("dual-"+t) for t in TASKS]
    assert max((d/"seal.json").stat().st_mtime_ns for d in dirs)<min(f.stat().st_mtime_ns for d in dirs for f in d.glob("search-*.json"))
    for task,d in zip(TASKS,dirs,strict=True):
        assert all(hash_file(d/f)==h for f,h in load(d/"seal.json").items())
        for r in load(d/"forecast.json"):
            if "i" not in r:
                continue
            records=[load(d/f"search-{s}-{r['i']}.json") for s in SEEDS]
            assert all(a["episode"]==r["episode"] for a in records)
            rows.append(dict(**r,task=task,times=[a["times"] for a in records]))
    arms_reverse=[r for r in rows if r["margin"]>0]
    different_hits=[r for r in rows if r["direct"][0]!=r["direct"][1]]
    dump(OUT/"dual-goal.json",dict(all=summary(rows),strict_reverse=summary(arms_reverse),
         different_direct_times=summary(different_hits),tasks={t:summary([r for r in rows if r["task"]==t]) for t in TASKS}))


def audit(task):
    d=OUT/("dual-"+task)
    with np.load(d/"input.npz") as z:
        p=dict(z)
    starts=np.load(d/"actions.npy")
    views=[target_pack(p,task,g) for g in (0,1)]
    env,push=environment(task)
    original=searched=0
    for r in load(d/"forecast.json"):
        if "i" not in r:
            continue
        i,q=r["i"],r["q"]
        assert p["eps"][q]==r["episode"]
        for u in starts[i]:
            actual=[first(task,env,push,v,q,u) for v in views]
            assert actual==r["direct"] and min(actual)>0
            original+=2
        for s in SEEDS:
            record=load(d/f"search-{s}-{i}.json")
            actual=[[[first(task,env,push,v,q,np.asarray(u)) for u in pair]
                     for v in views] for pair in record["actions"]]
            np.testing.assert_array_equal(actual,record["times"])
            searched+=8
    dump(d/"replay-check.json",dict(original=original,searched=searched))


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare(sys.argv[2])
    elif sys.argv[1]=="search":
        search(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[1]=="audit":
        audit(sys.argv[2])
    else:
        report()
