"""Predeclare a choice between two unexecuted tails and test the subsequent unmodified search."""
import sys
import numpy as np
import torch

from alias_start import OUT, dump, hash_file, load
from action_bounds import optimize
from center_contrast import cases
from gradient_conflict import first
from optimizer_memory import ROOT
from loss import forecast
from physics import environment
from prospective import model_for


def group(task,ep):
    return ep//101 if task=="pusht" else ep


def study(task):
    return {b:cases(task,ROOT/b) for b in ("equal-source","mean-edit")}


def prepare(task):
    torch.set_num_threads(1)
    dest = OUT / ("suffix-"+task)
    dest.mkdir(exist_ok=True)
    assert not (dest/"seal.json").exists()
    cohorts = study(task)
    items = []
    for batch,(_,pack,rows,actions) in cohorts.items():
        saved = load(ROOT/"first-hit"/task/f"paths-{batch}.json")
        for i,(r,s) in enumerate(zip(rows,saved,strict=True)):
            assert r["episode"]==s["episode"] and r["q"]==s["q"]
            k = s["before"][0]["first"]
            if 0<k<25:
                items.append((batch,i,r["episode"],r["q"],k))
    with np.load(ROOT/"factual-support"/task/"observations.npz") as z:
        bank,groups=z["actions"],group(task,z["eps"])
    rng=np.random.default_rng(759139)
    chosen={}
    for i in rng.permutation(len(items)):
        b,i,ep,q,k=items[i]
        if group(task,ep) not in chosen and group(task,ep) not in groups:
            chosen[group(task,ep)]=(b,i,ep,q,k)
        if len(chosen)==10:
            break
    model=model_for(task,bank.shape[-1]).requires_grad_(False)
    rows,starts,moves=[],[],[]
    for i,(b,index,ep,q,k) in enumerate(chosen.values()):
        _,p,_,a=cohorts[b]
        base=a[index,0]
        donors=rng.choice(len(bank),2,replace=False)
        pair=np.repeat(base[None],2,axis=0)
        pair[:,k:]=bank[donors,k:]
        assert not np.array_equal(pair[0],pair[1])
        raw=np.concatenate([pair,base[None]])
        u=torch.tensor((raw-p["mean"])/p["sd"],dtype=torch.float32).reshape(3,5,-1).requires_grad_()
        h=torch.from_numpy(p["start"][q]).reshape(1,1,-1).expand(3,1,-1)
        goal=torch.from_numpy(p["goal"][q]).reshape(1,-1)
        terminal=forecast(model,h[:2],u[:2])
        prefix=forecast(model,h[2:],u[2:,:(k+4)//5])
        vals=(torch.cat([terminal,prefix])-goal).square().sum(-1)
        grad=torch.autograd.grad(vals.sum(),u)[0].reshape(raw.shape)[:,:k].flatten(1).double()
        assert (grad.norm(dim=1)>1e-9).all()
        unit=grad/grad.norm(dim=1,keepdim=True)
        cos=(unit[:2]@unit[2]).numpy()
        perturb=-.25*np.sqrt(grad.shape[1])*unit[:2].numpy().reshape(2,k,-1)
        variants=np.repeat(base[None],2,axis=0).astype(float)
        variants[:,:k]+=perturb*p["sd"]
        rows.append(dict(index=i,batch=b,q=q,episode=ep,group=group(task,ep),k=k,
                         donors=donors.tolist(),scores=cos.tolist(),costs=vals[:2].detach().tolist()))
        starts.append(pair)
        moves.append(variants)
    np.save(dest/"starts.npy",starts)
    np.save(dest/"local.npy",moves)
    dump(dest/"forecast.json",rows)
    dump(dest/"seal.json",{f:hash_file(dest/f) for f in ("starts.npy","local.npy","forecast.json")})
    print(task,len(items),len(rows),"sealed",flush=True)


def run(task):
    torch.set_num_threads(1)
    dest=OUT/("suffix-"+task)
    assert all(hash_file(dest/f)==v for f,v in load(dest/"seal.json").items())
    starts=np.load(dest/"starts.npy")
    moves=np.load(dest/"local.npy")
    model=model_for(task,starts.shape[-1])
    env,push=environment(task)
    cohorts=study(task)
    for r in load(dest/"forecast.json"):
        i,q=r["index"],r["q"]
        out=dest/f"search-{i}.json"
        if out.exists():
            assert load(out)["episode"]==r["episode"]
            continue
        p=cohorts[r["batch"]][1]
        assert p["eps"][q]==r["episode"]
        actual=[first(task,env,push,p,q,v) for v in starts[i]]
        assert actual==[r["k"]]*2
        local=[first(task,env,push,p,q,v) for v in moves[i]]
        result=optimize(model,p,p["start"][q],p["goal"][q],starts[i],450977+i,False)
        hits=[first(task,env,push,p,q,v) for v in result]
        dump(out,dict(first=hits,local=local,actual=actual,episode=r["episode"],actions=result.tolist()))
        print(task,i+1,len(starts),flush=True)


if __name__=="__main__":
    {"prepare":prepare,"run":run}[sys.argv[1]](sys.argv[2])
