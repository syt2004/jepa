"""Can a factual log predict which final-layer update will improve action contrasts?"""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from motion_train import measure
from useful_residual import panels_for


def whiten(x):
    s,v=torch.linalg.eigh(x.T@x/len(x))
    return (v*(s+.01*s.max().clamp_min(1e-12)).rsqrt())@v.T


def ridge(x,y):
    u,s,v=torch.linalg.svd(x,full_matrices=False)
    return (v.T*(s/(s.square()+.1*s[0].square()).clamp_min(1e-15)))@(u.T@y)


def remove_history(h, targets, fit, val):
    """Estimate all conditional means with identical kernels and trajectory splits."""
    out=torch.zeros_like(targets)
    def residual(train,test):
        hx=h[train]
        scale=torch.pdist(hx).square().median().clamp_min(1e-12)
        kernel=lambda a:(-torch.cdist(a,hx).square()/scale).exp()
        gram=kernel(hx)
        gram.diagonal().add_(.1)
        y=targets[train]
        out[test]=targets[test]-y.mean(0)-kernel(h[test])@torch.linalg.solve(gram,y-y.mean(0))
    for group in fit.reshape(4,-1):
        residual(fit[~torch.isin(fit,group)],group)
    residual(fit,val)
    return out


def collect(model,h,a):
    reps=[]
    for z,u in zip(h.split(48),a.split(48)):
        p=model.predictor(z,u)[:,-1]
        reps.append(model.pred_proj.net[:-1](p))
    return torch.cat(reps).double()


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,raw=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    held=panel(task,HERE/f"fresh-{task}.npz")
    branches=panels_for(task)
    panels={k:b for k,b in branches.items() if "branches" in b}
    assert len(set(ids))==len(ids) and all(not set(ids)&set(b["ids"]) for b in panels.values())
    assert np.array_equal(held[2],panels["primary"]["ids"])
    model=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    original=head.weight.clone()
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    ae=model.action_encoder(u)
    middle=model.predict(x[:,:2],ae[:,:2])[:,-1:]
    imagined=torch.cat([x[:,:2],middle],1)
    phi=collect(model,imagined,ae)
    residual=(x[:,3]-head(phi.float())).double()
    history=torch.cat([x[:,:3].flatten(1),u[:,:2].flatten(1)],1).double()
    action=u[:,2].double()
    arrays=torch.cat([action,phi,residual],1)
    base_tests={}
    for tag,b in panels.items():
        h,prev,alts,end=[torch.from_numpy(b[k]) for k in ("pre","prefix","branches","end")]
        n,k=alts.shape[:2]
        mid=model.predict(h[:,:2],model.action_encoder(prev))[:,-1:]
        h=torch.cat([h[:,:2],mid],1).repeat_interleave(k,0)
        a=torch.cat([prev[:,None].expand(-1,k,-1,-1),alts[:,:,None]],2).flatten(0,1)
        feats=collect(model,h,model.action_encoder(a)).reshape(n,k,-1)
        err=end.double()-head(feats.float()).double()
        base_tests[tag]=(feats-feats.mean(1,keepdim=True),err-err.mean(1,keepdim=True))
    pack={"ids":{k:v["ids"].tolist() for k,v in panels.items()},"ref":measure(model,panels["primary"],held,task),"splits":{}}
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in SEEDS:
        p=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val=groups[p[:80]].flatten(),groups[p[80:]].flatten()
        assert not set(ids[p[:80]])&set(ids[p[80:]])
        clean=remove_history(history,arrays,train,val)
        q,f,r=clean.split([action.shape[1],phi.shape[1],residual.shape[1]],1)
        q=q@whiten(q[train])
        moments=lambda q0,v0:q0.T@v0/len(q0)
        b=moments(q[train],f[train])
        c=moments(q[train],r[train])
        d=ridge(b,c)
        ix=train.reshape(-1,3).roll(1,0).flatten()
        wrong=ridge(moments(q[ix],f[train]),moments(q[ix],r[train]))
        wrong*=d.norm()/wrong.norm().clamp_min(1e-12)
        methods={"moment":d,"wrong":wrong,"conditional_ridge":ridge(f[train],r[train]),
                 "factual_ridge":ridge(phi[train],residual[train])}
        row={"fit":ids[p[:80]].tolist(),"calibrate":ids[p[80:]].tolist(),"arms":{}}
        for mode,update in methods.items():
            bm=moments(q[val],f[val])@update
            cm=moments(q[val],r[val])
            ar=phi[val]@update
            slope=lambda a,b:float((a*b).sum()/a.square().sum().clamp_min(1e-15))
            alpha_log=slope(bm,cm)
            alpha_factual=slope(ar,residual[val])
            alpha=max(0,min(1,alpha_factual if mode=="factual_ridge" else alpha_log))
            arm={"log_alpha":alpha_log,"factual_alpha":alpha_factual,"step":alpha,"tests":{}}
            for tag,(bf,br) in base_tests.items():
                movement=bf@update
                dot=(movement*br).sum((1,2))
                mag=movement.square().sum((1,2))
                err0=br.square().sum((1,2))
                loss=(br-alpha*movement).square().sum((1,2))
                torch.testing.assert_close(loss,err0-2*alpha*dot+alpha**2*mag)
                arm["tests"][tag]={"dot":dot.tolist(),"movement":mag.tolist(),"base":err0.tolist(),"error":loss.tolist()}
            head.weight.copy_(original+alpha*update.T.float())
            arm["rollout"]=measure(model,panels["primary"],held,task)
            head.weight.copy_(original)
            row["arms"][mode]=arm
        pack["splits"][str(seed)]=row
    (HERE/f"action-moment-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
