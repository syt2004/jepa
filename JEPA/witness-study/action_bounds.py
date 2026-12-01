"""Test invariance to physical action bounds and predict failures before optimization."""
import hashlib
import json
import sys

import numpy as np
import torch

from data import read as raw_data
from gradient_conflict import first
from loss import forecast
from optimizer_memory import ROOT, TEST, read
from path_margin import NAT, replay_path, rows_for
from physics import environment
from prospective import model_for

OUT = ROOT/"action-bounds"


def dump(path,data):
    path.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(model,pack,h,g,raw):
    raw = np.asarray(raw)
    mean,sd = pack["mean"],pack["sd"]
    u = torch.tensor((raw-mean)/sd,dtype=torch.float32).reshape(len(raw),5,-1).requires_grad_()
    h = torch.from_numpy(h).reshape(1,1,-1).expand(len(u),1,-1)
    goal = torch.from_numpy(g).reshape(1,-1)
    cost = (forecast(model,h,u)-goal).square().sum(-1)
    deriv = torch.autograd.grad(cost.sum(),u)[0].reshape(raw.shape).numpy().astype(float)
    def over(t):
        tail = .5*torch.erfc(torch.from_numpy(t)/np.sqrt(2)).numpy()
        return np.exp(-.5*t*t)/np.sqrt(2*np.pi)-t*tail
    upper,lower = over((1-raw)/sd),over((1+raw)/sd)
    axes = (1,2)
    norm = np.abs(deriv).sum(axes)/np.sqrt(2*np.pi)
    def outward(d):
        return ((np.maximum(-d,0)*upper+np.maximum(d,0)*lower).sum(axes)/np.maximum(norm,1e-16)).tolist()
    return dict(outward=outward(deriv),reverse=outward(-deriv),
                exposure=(.5*(upper+lower).mean(axes)*np.sqrt(2*np.pi)).tolist())


def prepare(task):
    torch.set_num_threads(1)
    folder = OUT/task
    folder.mkdir(exist_ok=True)
    dest = folder/"fresh.npz"
    if not dest.exists():
        used = set()
        for filename in ("observations.npz","test.npz"):
            for f in ROOT.glob(f"**/{task}/{filename}"):
                with np.load(f) as z:
                    used.update(map(int,z["eps"]))
        def select(length):
            pool = [i for i in range(650,min(len(length),768)) if i not in used and length[i]>=26]
            return np.random.default_rng(141023).choice(pool,16,replace=False)
        pixels,a,_,_,eps,idx,state = raw_data(task,episode_selector=select,episode_limit=768)
        ref = ROOT/"prospective"/task/"observations.npz"
        with np.load(ref) as z:
            mean,sd = z["mean"],z["sd"]
        model = model_for(task,len(sd))
        with torch.no_grad():
            embeds = []
            for part in np.array_split(pixels,4):
                x = torch.from_numpy(part).permute(0,1,4,2,3).float()/255
                x = (x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
                embeds.append(model.encode({"pixels":x})["emb"].numpy())
        emb = np.concatenate(embeds)
        assert set(eps).isdisjoint(used)
        np.savez_compressed(dest,start=emb[:,0],goal=emb[:,1],actions=a,eps=eps,idx=idx,mean=mean,sd=sd,**state)
    with np.load(dest) as z:
        pack = dict(z)
    with np.load(ROOT/"support-holdout"/task/"test.npz") as z:
        donors = z["actions"]
        assert set(z["eps"]).isdisjoint(pack["eps"])
    model = model_for(task,len(pack["sd"])).requires_grad_(False)
    env,push = environment(task)
    rows,actions = [],[]
    for q,a in enumerate(pack["actions"]):
        rng = np.random.default_rng(337001+q)
        ids = rng.choice(len(donors),2,replace=False)
        if rng.integers(2):
            ids = ids[::-1]
        native = first(task,env,push,pack,q,a)
        row = dict(q=q,episode=int(pack["eps"][q]),natural=native,donors=ids.tolist())
        rows.append(row)
        if not native:
            continue
        for frac in (.25,.125,.0625):
            pair = a+frac*(donors[ids]-a)
            hits = [first(task,env,push,pack,q,v) for v in pair]
            if all(hits) and np.linalg.norm(pair[1]-pair[0])>1e-5:
                row.update(fraction=frac,index=len(actions),first=hits,
                           risk=score(model,pack,pack["start"][q],pack["goal"][q],pair))
                actions.append(pair)
                break
    assert not list(folder.glob("search-*.json"))
    np.save(folder/"initial.npy",np.asarray(actions))
    dump(folder/"forecast.json",rows)
    (folder/"sealed.json").write_text(json.dumps({p:hash_file(folder/p) for p in ("fresh.npz","initial.npy","forecast.json")}))
    print(task,len(rows),len(actions),"frozen",flush=True)


@torch.inference_mode()
def optimize(model,pack,starts,goals,initial,noise_seed,do_project):
    dim = len(pack["sd"])
    # Each invocation shares exactly the same innovations across both initializations.
    gen = torch.Generator().manual_seed(noise_seed)
    mu = torch.tensor(pack["mean"],dtype=torch.float32)
    sd = torch.tensor(pack["sd"],dtype=torch.float32)
    lower,upper = ((-1-mu)/sd).repeat(5),((1-mu)/sd).repeat(5)
    center = torch.tensor((initial-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(2,5,-1)
    std = torch.ones_like(center)
    h = torch.from_numpy(starts).reshape(1,1,-1).expand(300,1,-1)
    goal = torch.from_numpy(goals).reshape(1,-1)
    for _ in range(30):
        noise = torch.randn((300,5,5*dim),generator=gen)
        plans = center[:,None]+std[:,None]*noise[None]
        plans[:,0] = center
        for arm in (0,1):
            u = plans[arm]
            costs = (forecast(model,h,u.clamp(min=lower,max=upper) if do_project else u)-goal).square().sum(-1)
            elite = u[costs.topk(30,largest=False).indices]
            center[arm],std[arm] = elite.mean(0),elite.std(0)
    return center.numpy().reshape(initial.shape)*pack["sd"]+pack["mean"]


def experiment(task,projected):
    torch.set_num_threads(1)
    folder = OUT/task
    assert all(hash_file(folder/p)==v for p,v in read(folder/"sealed.json").items())
    with np.load(folder/"fresh.npz") as z:
        pack = dict(z)
    actions = np.load(folder/"initial.npy")
    rows = [r for r in read(folder/"forecast.json") if "index" in r]
    model = model_for(task,len(pack["sd"]))
    env,push = environment(task)
    for i,r in enumerate(rows):
        q = r["q"]
        path = folder/f"search-{projected}-{q}.json"
        if path.exists():
            assert read(path)["episode"]==r["episode"]
            continue
        result = optimize(model,pack,pack["start"][q],pack["goal"][q],actions[i],673201+q,projected=="projected")
        hits = [first(task,env,push,pack,q,a) for a in result]
        dump(path,dict(q=q,episode=r["episode"],first=hits,actions=result.tolist()))
        print(task,projected,i+1,len(rows),flush=True)


def archived(task):
    torch.set_num_threads(1)
    env,push = environment(task)
    table = []
    for batch in (*TEST,NAT):
        pack,rows = rows_for(task,batch,True)
        model = model_for(task,len(pack["sd"])).requires_grad_(False)
        for r in rows:
            q = r["q"]
            risk = score(model,pack,r["h"],r["g"],r["raw"])
            values = []
            for seed in r["plans"]:
                clipped = np.clip(seed,-1,1)
                stack = np.concatenate([seed,clipped])
                h = torch.from_numpy(r["h"]).reshape(1,1,-1).expand(len(stack),1,-1)
                with torch.no_grad():
                    u = torch.tensor((stack-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(stack),5,-1)
                    cost = (forecast(model,h,u)-torch.from_numpy(r["g"]).reshape(1,-1)).square().sum(-1)
                    c = cost.reshape(2,len(seed)).numpy()
                arms = []
                for j,(a,b) in enumerate(zip(seed,clipped,strict=True)):
                    paths = [replay_path(task,env,push,pack,q,v) for v in (a,b)]
                    hits = [first(task,env,push,pack,q,v) for v in (a,b)]
                    arms.append(dict(raw=float(c[0,j]),clip=float(c[1,j]),first=hits,
                                     outside=int((a!=b).sum()),coordinates=int(a.size),
                                     path_delta=float(np.abs(paths[0]-paths[1]).max())))
                values.append(arms)
            table.append(dict(task=task,batch=batch,q=q,episode=r["episode"],group=r["group"],
                              risk=risk,search=values))
        print(task,batch,len(rows),flush=True)
    dump(OUT/f"{task}-archive.json",table)


def control(task):
    torch.set_num_threads(1)
    pack,rows = rows_for(task,"probability",True)
    row = rows[0]
    model = model_for(task,len(pack["sd"]))
    actual = optimize(model,pack,row["h"],row["g"],row["raw"],713413+row["q"],False)
    error = float(abs(actual-row["plans"][0]).max())
    np.testing.assert_allclose(actual,row["plans"][0],atol=2e-5,rtol=2e-5)
    dump(OUT/f"{task}-control.json",dict(q=row["q"],episode=row["episode"],max_error=error))
    print(task,"baseline matched",error,flush=True)


if __name__=="__main__":
    if sys.argv[1] in ("raw","projected"):
        experiment(sys.argv[2],sys.argv[1])
    else:
        {"prepare":prepare,"archive":archived,"control":control}[sys.argv[1]](sys.argv[2])
