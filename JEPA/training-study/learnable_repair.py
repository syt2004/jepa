"""Can source-only features predict the part of a LeWM error that propagates?"""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE, ROOT, SEEDS, TASKS, panel, model_for
from update_report import improvement


def fold_ids(n):
    folds=np.empty(n,dtype=int)
    folds[np.random.default_rng(74257).permutation(n)]=np.arange(n)%4
    return folds


def ridge(x,y,penalty):
    """Intercept plus ridge. The dimensionless penalty multiplies the mean kernel diagonal."""
    mx,my=x.mean(0),y.mean(0)
    xc=x-mx
    k=xc@xc.T
    alpha=penalty*k.diag().mean().clamp_min(1e-12)
    w=xc.T@torch.linalg.solve(k+alpha*torch.eye(len(k),dtype=k.dtype),y-my)
    return w,my-mx@w


def train_probe(x,y,groups):
    """Tune on training episodes only. Include intercept and no-change candidates."""
    ux,inv=np.unique(groups,return_inverse=True)
    folds=fold_ids(len(ux))[inv]
    options=("zero","bias",.001,.01,.1,1.,10.)
    def fit(mask,o):
        xx,yy=x[mask],y[mask]
        if o in ("zero","bias"):
            return torch.zeros((x.shape[1],y.shape[1]),dtype=x.dtype), yy.mean(0) if o=="bias" else torch.zeros_like(yy[0])
        return ridge(xx,yy,o)
    losses=[]
    for o in options:
        ts=[]
        for f in range(4):
            w,b=fit(folds!=f,o)
            ts.append(((x[folds==f]@w+b-y[folds==f])**2).sum())
        losses.append(float(sum(ts)))
    best=options[int(np.argmin(losses))]
    return *fit(np.ones(len(x),dtype=bool),best),best


def run(task,replicate=False):
    ps=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in ps]) for i in (0,1))
    ids=np.concatenate([p[2] for p in ps])
    test_path=HERE/(f"fresh-{task}.npz" if replicate else f"separation-holdout-{task}.npz")
    tz,tu,tids=panel(task,test_path)
    assert len(np.unique(np.r_[ids,tids]))==len(ids)+len(tids)
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer=m.pred_proj.net[-1]
    W=layer.weight.detach().clone()
    b=layer.bias.detach().clone()
    def feat(x,a):
        raw=m.predictor(x,a)
        return m.pred_proj.net[:-1](raw.flatten(0,1)).reshape(len(x),x.shape[1],-1)
    def windows(x):
        return torch.stack([x[:,i:i+4] for i in range(3)],1).flatten(0,1)
    def actions(x):
        a=m.action_encoder(x)
        return torch.stack([a[:,i:i+3] for i in range(3)],1).flatten(0,1)
    x,tx=windows(z),windows(tz)
    a,ta=actions(u),actions(tu)
    h,th=feat(x[:,:3],a),feat(tx[:,:3],ta)
    base=F.linear(h,W,b)
    test_base=F.linear(th,W,b)
    # Verify the causal writer did not use the true middle frame through a noncausal path.
    torch.testing.assert_close(h[:,1],feat(x[:,:2],a[:,:2])[:,-1],rtol=3e-4,atol=1e-4)
    inputs=h[:,1].double()
    target=(x[:,2]-base[:,1]).double()
    group=np.repeat(ids,3)
    folds=fold_ids(len(ids)).repeat(3)
    oof=torch.empty_like(target)
    selected=[]
    for f in range(0 if replicate else 4):
        w,bias,opt=train_probe(inputs[folds!=f],target[folds!=f],group[folds!=f])
        oof[folds==f]=inputs[folds==f]@w+bias
        selected.append(opt)
    w,bias,opt=train_probe(inputs,target,group)
    test_r=(th[:,1].double()@w+bias).float()
    def read(x,a,mid):
        return F.linear(feat(torch.cat([x[:,:2],mid[:,None]],1),a)[:,-1],W,b)
    clean=read(tx,ta,tx[:,2])
    probe={}
    for name,r in {"native":torch.zeros_like(test_r),"predictable":test_r,"bias":target.mean(0).float(),
                   "wrong_episode":test_r.reshape(len(tids),3,-1).roll(1,0).reshape_as(test_r),
                   "oracle":tx[:,2]-test_base[:,1]}.items():
        mid=test_base[:,1]+r
        future=read(tx,ta,mid)
        err={"one":mid-tx[:,2],"transport":future-clean,"next":future-tx[:,3]}
        probe[name]={k:v.square().mean(-1).reshape(len(tids),3).mean(1).tolist() for k,v in err.items()}
    with torch.no_grad():
        targets={}
        if not replicate:
            repairs=oof.float()
            wrong=repairs.reshape(len(ids),3,-1).roll(1,0).reshape_as(repairs)
            for key,mid in {"predictable":base[:,1]+repairs,"wrong":base[:,1]+wrong,"oracle_state":x[:,2]}.items():
                targets[key]=read(x,a,mid)
        test_a=m.action_encoder(tu)
    @torch.no_grad()
    def rollout(weight,bias):
        path=tz[:,:1]
        rows=[]
        for i in range(5):
            future=F.linear(feat(path[:,-3:],test_a[:,max(0,i-2):i+1])[:,-1],weight,bias)
            rows.append((future-tz[:,i+1]).square().mean(-1).tolist())
            path=torch.cat([path,future[:,None]],1)
        return rows
    pack={"ids":tids.tolist(),"train":ids.tolist(),"tuning":selected+[opt],"probe":probe,
          "native":rollout(W,b),"folded_ridge":rollout(W+w.T.float(),b+bias.float()),"arms":{}}
    if replicate:
        (HERE/f"learnable-repeat-{task}.json").write_text(json.dumps(pack,allow_nan=False))
        return
    for seed in SEEDS:
        for arm in ("one","two","predictable","wrong","oracle_state"):
            weight=W.clone().requires_grad_()
            intercept=b.clone().requires_grad_()
            optimizer=torch.optim.AdamW([weight,intercept],lr=5e-5,weight_decay=.001)
            generator=torch.Generator().manual_seed(seed+315)
            for _ in range(48):
                ix=torch.randint(len(x),(16,),generator=generator)
                pred=F.linear(h[ix],weight,intercept)
                loss=(pred-x[ix,1:]).square().mean()
                if arm=="two":
                    ctx=torch.cat([x[ix,:2],pred[:,1:2]],1)
                    out=F.linear(feat(ctx,a[ix])[:,-1],weight,intercept)
                    loss=loss+(out-x[ix,3]).square().mean()
                elif arm in targets:
                    out=read(x[ix],a[ix],pred[:,1])
                    loss=loss+(out-targets[arm][ix]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([weight,intercept],1.,error_if_nonfinite=True)
                optimizer.step()
            pack["arms"].setdefault(arm,[]).append({"seed":seed,"mse":rollout(weight,intercept)})
    (HERE/f"learnable-repair-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,pack["tuning"],{k:round(improvement(np.array(probe['predictable'][k]),np.array(probe['native'][k]))[0],2) for k in ("one","transport","next")},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in TASKS:
        run(t,"--replicate" in sys.argv)
