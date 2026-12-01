"""Pick among updates with the same predictions on every observed training window."""
import json
import sys
import numpy as np
import torch
from action_moment import collect,ridge
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from motion_train import measure
from useful_residual import panels_for


def constrained_updates(features,target,radius):
    """Solve the projected trust-region least squares problem by a 1-D multiplier search."""
    u,s,v=torch.linalg.svd(features,full_matrices=False)
    keep=s>s[0]*1e-9
    u,s,v=u[:,keep],s[keep],v[keep]
    coord=u.T@target
    weights=coord.square().sum(1)
    energy=target.square().sum()
    remainder=(energy-weights.sum()).clamp_min(0)
    def value(lam):
        denom=s.square()+lam
        cost=(weights*(s/denom).square()).sum().sqrt()
        loss=(remainder+(weights*(lam/denom).square()).sum())/energy
        return float(cost),float(loss)
    def bisect(fn):
        lo,hi=0.,float(s[0].square())
        while fn(hi):
            hi*=2
        for _ in range(68):
            mid=(lo+hi)/2
            if fn(mid):
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2
    def delta(lam):
        return v.T@((s/(s.square()+lam))[:,None]*coord)
    updates={}
    curve={}
    for size in (1,4,16):
        limit=float(radius)*size
        lam=bisect(lambda v:value(v)[0]>limit) if value(0.)[0]>limit else 0.
        update=delta(lam)
        ratio=(features@update-target).square().sum()/energy
        assert abs(float(ratio)-value(lam)[1])<1e-6 and update.norm()<=limit*(1+1e-6)
        curve[str(size)]=float(ratio)
        if size in (1,4):
            updates[str(size)]=update
    if value(0.)[1]<.5:
        lam=bisect(lambda v:value(v)[1]<.5)
        half=value(lam)[0]/float(radius)
    else:
        half=None
    return updates,curve,half


@torch.no_grad()
def run(task,frontier=False):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,raw=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    held=panel(task,HERE/f"fresh-{task}.npz")
    branches=panels_for(task)["primary"]
    assert np.array_equal(held[2],branches["ids"]) and not set(ids)&set(held[2])
    model=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    original=head.weight.clone()
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    ac=model.action_encoder(raw.unfold(1,3,1).transpose(2,3).flatten(0,1))
    def weight(delta):
        head.weight.copy_(original+delta.T.float())
    def path(h,a):
        single=model.predict(h[:,:3],a)
        state=torch.cat([h[:,:2],single[:,1:2]],1)
        return single,state,collect(model,state,a)
    base_features=[]
    for j in range(1,4):
        base_features.append(collect(model,x[:,:j],ac[:,:j]))
    _,_,phi=path(x,ac)
    residual=(x[:,3]-head(phi.float())).double()
    rows=torch.arange(len(ids)*3).reshape(-1,3)
    ref=measure(model,branches,held,task)
    result={"ids":held[2].tolist(),"ref":ref,"splits":{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        p=torch.randperm(len(ids),generator=gen)
        fit,val=rows[p[:80]].flatten(),rows[p[80:]].flatten()
        hx,a=x[fit],ac[fit]
        ordinary=ridge(phi[fit],residual[fit])
        move=phi[val]@ordinary
        step=((move*residual[val]).sum()/move.square().sum().clamp_min(1e-16)).clamp(0,1)
        first=ordinary*step
        weight(first)
        single,history,logged=path(hx,a)
        terminal=head(logged.float()).clone()
        # Also include initial rollout features, so the ordinary update is in the preserved row span.
        anchors=torch.cat([f[fit] for f in base_features]+[phi[fit],logged],0)
        _,s,v=torch.linalg.svd(anchors,full_matrices=False)
        v=v[s>1e-8*s[0]]
        def alternate(offset):
            # Same within-episode window offset, from a different episode; fixed model query, no labels.
            idx=torch.arange(len(fit)).reshape(-1,3).roll(offset,0).flatten()
            foreign=torch.cat([a[:,:2],a[idx,2:3]],1)
            return collect(model,history,foreign)-logged
        diff=torch.cat([alternate(i) for i in (1,7)],0)
        directions=diff-(diff@v.T)@v
        adjust=ridge(directions,-diff@first)
        adjust-=v.T@(v@adjust)
        adjust*=min(1.,float(first.norm()/adjust.norm().clamp_min(1e-15)))
        # A null-space control with an unrelated matching of fork directions to requested corrections.
        shuffled=ridge(directions,-(diff@first).reshape(2,-1,3,first.shape[1]).roll(1,1).reshape(len(diff),-1))
        shuffled-=v.T@(v@shuffled)
        shuffled*=adjust.norm()/shuffled.norm().clamp_min(1e-15)
        record={"fit":ids[p[:80]].tolist(),"calibrate":ids[p[80:]].tolist(),"rank":len(v),"feature_dim":phi.shape[1],
                "step":float(step),"relative_adjustment":float(adjust.norm()/first.norm().clamp_min(1e-15)),"arms":{}}
        candidates={"ordinary":first,"protected":first+adjust,"mirror":first-adjust,"shuffled":first+shuffled}
        if frontier:
            updates,curve,half=constrained_updates(directions,-diff@first,first.norm())
            record.update(curve=curve,half=half)
            candidates={"ordinary":first}
            for size,row in updates.items():
                correction=row-v.T@(v@row)
                candidates["exact"+size]=first+correction
                candidates["mirror"+size]=first-correction
        for mode,delta in candidates.items():
            weight(delta)
            check,_,last=path(hx,a)
            out=head(last.float())
            torch.testing.assert_close(check,single,rtol=1e-4,atol=1e-4)
            torch.testing.assert_close(out,terminal,rtol=1e-4,atol=1e-4)
            record["arms"][mode]={"single_max":float((check-single).abs().max()),"two_max":float((out-terminal).abs().max()),
                "fork_change":float((diff@delta).square().sum()/(diff@first).square().sum().clamp_min(1e-16)),
                "parameter_norm":float(delta.norm()),"scores":measure(model,branches,held,task)}
        torch.testing.assert_close((first+adjust).norm(),(first-adjust).norm(),atol=1e-7,rtol=1e-5)
        result["splits"][str(seed)]=record
        head.weight.copy_(original)
    label="factual-frontier" if frontier else "factual-null"
    (HERE/f"{label}-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],"--frontier" in sys.argv[2:])
