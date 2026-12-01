"""Seal the goal preference averaged over an independent, fixed neighborhood of each warm start."""
import sys

import numpy as np
import torch

from action_bounds import hash_file
from alias_start import OUT, dump, load
from dual_goal import SEEDS, TASKS, summary
from loss import forecast
from path_margin_report import describe, weights
from prospective import model_for


@torch.inference_mode()
def seal():
    torch.set_num_threads(1)
    assert not (OUT/"dual-neighborhood-seal.json").exists()
    scores=[]
    for t in TASKS:
        d=OUT/("dual-"+t)
        assert all(hash_file(d/f)==h for f,h in load(d/"seal.json").items())
        with np.load(d/"input.npz") as z:
            p=dict(z)
        plans=np.load(d/"actions.npy")
        model=model_for(t,len(p["sd"]))
        rng=torch.Generator().manual_seed(531113)
        half=torch.randn((16,5,5*len(p["sd"])),generator=rng)
        noise=torch.cat([half,-half])
        for r in load(d/"forecast.json"):
            if "i" not in r:
                continue
            q=r["q"]
            u=torch.tensor((plans[r["i"]]-p["mean"])/p["sd"],dtype=torch.float32).reshape(2,5,-1)
            h=torch.from_numpy(p["start"][q]).reshape(1,1,-1)
            g=torch.from_numpy(p["goals"][q]).double()
            endpoints=forecast(model,h.expand(64,-1,-1),(u[:,None]+noise).reshape(64,5,-1)).reshape(2,32,-1).double()
            cost=(endpoints[None]-g[:,None,None]).square().sum(-1).mean(-1)
            mean=endpoints.mean(1)
            spread=(endpoints-mean[:,None]).square().sum(-1).mean(-1)
            torch.testing.assert_close(cost,(mean[None]-g[:,None]).square().sum(-1)+spread)
            center=(forecast(model,h.expand(2,-1,-1),u)[None].double()-g[:,None]).square().sum(-1)
            np.testing.assert_allclose(center.numpy(),r["cost"],rtol=1e-4,atol=1e-4)
            scores.append(dict(task=t,episode=r["episode"],i=r["i"],cost=cost.tolist(),spread=spread.tolist()))
    f=OUT/"dual-neighborhood-forecast.json"
    dump(f,scores)
    count=sum(len(list((OUT/("dual-"+t)).glob("search-*.json"))) for t in TASKS)
    dump(OUT/"dual-neighborhood-seal.json",dict(sha256=hash_file(f),written_results=count))


def report():
    f=OUT/"dual-neighborhood-forecast.json"
    seal=load(OUT/"dual-neighborhood-seal.json")
    assert hash_file(f)==seal["sha256"]
    rows,delta=[],[]
    late=[]
    for s in load(f):
        d=OUT/("dual-"+s["task"])
        r=next(v for v in load(d/"forecast.json") if v.get("i")==s["i"])
        assert r["episode"]==s["episode"]
        files=[d/f"search-{seed}-{s['i']}.json" for seed in SEEDS]
        late.append(all(result.stat().st_mtime_ns>(OUT/"dual-neighborhood-seal.json").stat().st_mtime_ns for result in files))
        times=[load(path)["times"] for path in files]
        y=(np.array(times)>0).astype(float)
        gap=np.stack([y[:,i,i,0]-y[:,i,i,1] for i in (0,1)],axis=1)
        cost=np.array(s["cost"])
        raw=np.array(r["cost"])
        vote=np.sign(cost[:,1]-cost[:,0])
        raw_vote=np.sign(raw[:,1]-raw[:,0])
        delta.append(((vote-raw_vote)[None]*gap/2).mean())
        rows.append(dict(**{**r,"cost":s["cost"]},task=s["task"],times=times))
    w=weights(rows)
    w/=w.sum(1,keepdims=True)
    out=dict(all=summary(rows),vs_original=describe(w@delta),written_before_seal=seal["written_results"])
    keep=[r for r,after in zip(rows,late,strict=True) if after]
    if keep:
        out["both_results_written_after_seal"]=summary(keep)
    dump(OUT/"dual-neighborhood.json",out)


if __name__=="__main__":
    if sys.argv[1]=="seal":
        seal()
    else:
        report()
