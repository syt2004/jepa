"""Train on the observed change under one physical tick of window displacement."""
import json
import sys

import numpy as np
import torch

from action_gradient_transfer import summarize as reduction
from action_plane_summary import summarize as accuracy
from choice_pixels import images
from data import read
from method_pilot import HERE, ROOT, SEEDS, model_for
from repair_shared_write import score
from trace_offset import test_sets


def get_clips(task,tests,return_ticks=False):
    blocked=set().union(*(v[0] for v in tests.values()))
    if task=="reacher":
        with np.load(HERE/"reacher-appearance-field.npz") as f:
            blocked.update(f["fit"].tolist())
    def choose(lengths):
        rng=np.random.default_rng(820164)
        valid=np.flatnonzero(lengths>=26)
        if task=="pusht":
            groups=valid//101
            allowed=np.array(sorted(set(groups)-blocked))
            selected=rng.choice(allowed,96,replace=False)
            return np.array([rng.choice(valid[groups==g]) for g in selected])
        return rng.choice(np.array(sorted(set(valid)-blocked)),96,replace=False)
    offsets=[0,1,5,6,10,11,15,16]
    raw,u,_,_,episodes,indices,_=read(task,episode_selector=choose,episode_limit=320,pixel_offsets=offsets)
    groups=episodes//101 if task=="pusht" else episodes
    assert len(set(groups))==len(groups) and set(groups).isdisjoint(blocked)
    with np.load(ROOT/"prospective"/task/"observations.npz") as archive:
        action=torch.tensor((u-archive["mean"])/archive["sd"],dtype=torch.float32)
    model=model_for(task,u.shape[-1]).eval().requires_grad_(False)
    with torch.no_grad():
        flat=torch.from_numpy(raw).reshape(-1,*raw.shape[2:])
        z=torch.cat([model.encode({"pixels":images(batch[:,None])})["emb"][:,0] for batch in flat.split(8)])
        z=z.reshape(len(groups),4,2,-1).transpose(1,2)
        a=torch.stack([action[:,s:s+15].reshape(len(groups),3,-1) for s in (0,1)],1)
        a=model.action_encoder(a.flatten(0,1)).reshape(len(groups),2,3,-1)
    result=model,z,a,groups,episodes,indices
    if return_ticks:
        return (*result,action[:,[0,5,10,15]])
    return result


def run(task):
    tests=test_sets(task,set())
    model,z,a,groups,episodes,indices=get_clips(task,tests)
    head=model.pred_proj.net[-1]
    original=head.weight.clone()
    def forecast(ix):
        obs,commands=z[ix].flatten(0,1),a[ix].flatten(0,1)
        mid=model.predict(obs[:,:2],commands[:,:2])[:,-1]
        q=model.predict(torch.cat((obs[:,:2],mid[:,None]),1),commands)[:,-1]
        return mid.reshape(len(ix),2,-1),q.reshape(len(ix),2,-1)
    def difference(x):
        return x[:,1]-x[:,0]
    def energy(x):
        return x.double().square().flatten(1).mean(1)
    held=torch.arange(72,96)
    with torch.no_grad():
        _,f=forecast(held)
        truth=difference(z[held,:,3])
        err=difference(f)-truth
        latest=difference(z[held,:,1]) # Last genuinely visible frame for a two-step rollout
        diagnostic={"native_error_over_zero_velocity":float(energy(err).sum()/energy(truth).sum()),
                    "latest_motion_error_over_zero_velocity":float(energy(latest-truth).sum()/energy(truth).sum())}
    stages={name:{} for name in tests}
    local={}
    result={"groups":groups.tolist(),"episodes":episodes.tolist(),"raw_start":indices.tolist(),
            "local_test":groups[held].tolist(),"physical_test":{k:v[0] for k,v in tests.items()},
            "diagnosis":diagnostic,"train":{}}
    for seed in SEEDS:
        order=torch.randperm(72,generator=torch.Generator().manual_seed(seed))
        fit=order[:56]
        result["train"][str(seed)]=groups[fit].tolist()
        head.weight.requires_grad_(True)
        mid,p=forecast(fit)
        y=z[fit,:,3]
        e=p-y
        factual=energy(mid-z[fit,:,2]).mean()+energy(e).mean()
        primary,=torch.autograd.grad(factual,head.weight,retain_graph=True)
        # All scores see the same two point targets in the primary loss.
        aux={"overlap":difference(e),"foreign_pair":e[:,1]-e[:,0].roll(1,0),
             "motion_copy":difference(p)-difference(z[fit,:,1]),
             "wrong_increment":difference(p)-difference(y).roll(1,0),
             "extra_terminal":e}
        updates={"ordinary":primary}
        for mode,loss in aux.items():
            grad,=torch.autograd.grad(energy(loss).mean(),head.weight,retain_graph=True)
            updates[mode]=primary+grad*primary.norm()/grad.norm().clamp_min(1e-20)
        head.weight.requires_grad_(False)
        for mode,g in updates.items():
            head.weight.copy_(original-.003*original.norm()*g/g.norm())
            with torch.no_grad():
                _,q=forecast(held)
                local.setdefault(mode,[]).append(energy(difference(q)-truth))
                for name,panel in tests.items():
                    stages[name].setdefault(mode,[]).append(score(model,panel))
        head.weight.copy_(original)
    result["local_vs"]={}
    own=torch.stack(local["overlap"]).mean(0)
    for name,vals in local.items():
        ref=torch.stack(vals).mean(0)
        result["local_vs"][name]=reduction(ref-own,ref)
    result["physics"]={}
    for name,runs in stages.items():
        hit={k:[v[1] for v in vals] for k,vals in runs.items()}
        errs={k:torch.stack([v[0] for v in vals]).mean(0) for k,vals in runs.items()}
        result["physics"][name]={k:{"accuracy":accuracy(hit,k)["overlap"],"mse":reduction(errs[k]-errs["overlap"],errs[k])}
                                 for k in hit if k!="overlap"}
    (HERE/f"overlap-phase-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,diagnostic,result["local_vs"]["ordinary"],result["physics"]["natural"]["ordinary"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    for task_name in sys.argv[1:]:
        run(task_name)
