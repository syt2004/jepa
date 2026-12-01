"""Cross-fitted path targets, with a matched ablation for propagated prefix repairs."""
import json
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F
from learnable_repair import HERE,ROOT,SEEDS,TASKS,panel,model_for,fold_ids


def predict_ridge(features,targets,query,penalty):
    x=features-features.mean(0)
    gram=x@x.T
    scaled=penalty*gram.diag().mean().clamp_min(1e-12)
    dual=torch.linalg.solve(gram+torch.eye(len(x),dtype=x.dtype)*scaled,targets-targets.mean(0))
    return targets.mean(0)+((query-features.mean(0))@x.T)@dual


def predict_oof(h,r,ids):
    """Nested tuning by complete episodes. Never learn a correction from its own episode."""
    x,y=h.double(),r.double()
    groups=np.repeat(ids,3)
    outer=fold_ids(len(ids)).repeat(3)
    out=torch.empty_like(y)
    choices=[]
    options=("zero","bias",.001,.01,.1,1.,10.)
    def predict(train,query,option):
        if option=="zero":
            return torch.zeros_like(y[query])
        if option=="bias":
            return y[train].mean(0).expand(int(query.sum()),-1)
        return predict_ridge(x[train],y[train],x[query],option)
    for f in range(4):
        train=outer!=f
        held=~train
        in_groups,inv=np.unique(groups[train],return_inverse=True)
        inner=np.full(len(x),-1)
        inner[train]=fold_ids(len(in_groups))[inv]
        losses=[]
        for option in options:
            losses.append(sum(float((predict(train&(inner!=j),inner==j,option)-y[inner==j]).square().sum()) for j in range(4)))
        choice=options[int(np.argmin(losses))]
        out[held]=predict(train,held,choice)
        choices.append(choice)
    return out.float(),choices


def run(task, solve_only=False):
    ps=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in ps]) for i in (0,1))
    ids=np.concatenate([p[2] for p in ps])
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer=m.pred_proj.net[-1]
    w0,b0=layer.weight.detach(),layer.bias.detach()
    def feat(x,a):
        h=m.predictor(x,a)
        return m.pred_proj.net[:-1](h.flatten(0,1)).reshape(len(x),x.shape[1],-1)
    def reader(path,actions,w,b):
        return F.linear(feat(path[:,-3:],actions[:,-3:])[:,-1],w,b)
    sets={}
    for name,path in (("primary",HERE/f"separation-holdout-{task}.npz"),("repeat",HERE/f"fresh-{task}.npz")):
        tz,tu,tids=panel(task,path)
        assert not set(ids).intersection(tids)
        sets[name]=(tz,m.action_encoder(tu),tids)
    @torch.no_grad()
    def evaluate(w,b):
        out={}
        for name,(tz,a,_) in sets.items():
            path=tz[:,:1]
            err=[]
            for j in range(5):
                nxt=reader(path,a[:,:j+1],w,b)
                err.append((nxt-tz[:,j+1]).square().mean(-1).tolist())
                path=torch.cat([path,nxt[:,None]],dim=1)
            out[name]=err
        return out
    x=torch.stack([z[:,i:i+4] for i in range(3)],1).flatten(0,1)
    act=m.action_encoder(u)
    a=torch.stack([act[:,i:i+3] for i in range(3)],1).flatten(0,1)
    htrue=feat(x[:,:3],a)
    initial=x[:,:1]
    path=initial
    original_h=[]
    choices=[]
    repairs=[]
    tick=time.perf_counter()
    for j in range(3):
        h=feat(path,a[:,:j+1])[:,-1]
        nxt=F.linear(h,w0,b0)
        original_h.append(h)
        repair,choice=predict_oof(h,x[:,j+1]-nxt,ids)
        repairs.append(repair)
        choices.append(choice)
        path=torch.cat([path,nxt[:,None]],1)
    repairs=torch.stack(repairs,1)
    virtual=torch.cat([initial,path[:,1:]+repairs],1)
    def path_features(p):
        return torch.stack([feat(p[:,:j+1],a[:,:j+1])[:,-1] for j in range(3)],1)
    hv=path_features(virtual)
    carried=F.linear(hv,w0,b0)-path[:,1:]
    # Advancing the repaired prefix and then adding only the outstanding repair exactly hits the target.
    torch.testing.assert_close(F.linear(hv,w0,b0)+repairs-carried,virtual[:,1:],rtol=1e-4,atol=2e-6)
    shuffled=repairs.reshape(len(ids),3,3,-1).roll(1,0).reshape_as(repairs)
    vsh=torch.cat([initial,path[:,1:]+shuffled],1)
    fits={"path":(hv,virtual[:,1:]),
          "double":(hv,F.linear(hv,w0,b0)+repairs),
          "direct":(torch.stack(original_h,1),virtual[:,1:]),
          "shuffled":(path_features(vsh),vsh[:,1:])}
    prepare=time.perf_counter()-tick
    pack={"ids":{k:v[2].tolist() for k,v in sets.items()},"train":ids.tolist(),
          "choices":choices,"setup_seconds":prepare,"native":evaluate(w0,b0),"arms":{},
          "carried_to_total_rms":(carried.square().mean((0,2))/repairs.square().mean((0,2)).clamp_min(1e-12)).sqrt().tolist()}
    if solve_only:
        # Each arm receives the same real windows, number of regression rows and penalty grid.
        fits["one"]=(htrue,x[:,1:])
        pack["ridge"]={}
        for arm,(hv_arm,tgt) in fits.items():
            inp=torch.cat([htrue.flatten(0,1),hv_arm.flatten(0,1)]).double()
            y=torch.cat([x[:,1:].flatten(0,1),tgt.flatten(0,1)]).double()
            err=y-(inp@w0.double().T+b0.double())
            mx,my=inp.mean(0),err.mean(0)
            xc=inp-mx
            gram=xc@xc.T
            eig,vec=torch.linalg.eigh(gram)
            scale=gram.diag().mean()
            projected=vec.T@(err-my)
            pack["ridge"][arm]={}
            for lam in (.1,1.,10.):
                dual=vec@(projected/(eig.clamp_min(0)+lam*scale)[:,None])
                delta=xc.T@dual
                bias=my-mx@delta
                pack["ridge"][arm][str(lam)]=evaluate(w0+delta.T.float(),b0+bias.float())
        (HERE/f"path-solve-{task}.json").write_text(json.dumps(pack,allow_nan=False))
        print("closed-form",task,flush=True)
        return
    arms=("one","two","three","path","double","direct","shuffled")
    for seed in SEEDS:
        for arm in np.random.default_rng(seed).permutation(arms):
            w=w0.clone().requires_grad_()
            b=b0.clone().requires_grad_()
            opt=torch.optim.AdamW([w,b],lr=5e-5,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed+315)
            tick=time.perf_counter()
            for _ in range(48):
                idx=torch.randint(len(x),(16,),generator=gen)
                pred=F.linear(htrue[idx],w,b)
                loss=(pred-x[idx,1:]).square().mean()
                if arm=="two":
                    ctx=torch.cat([x[idx,:2],pred[:,1:2]],1)
                    loss=loss+(reader(ctx,a[idx],w,b)-x[idx,3]).square().mean()
                elif arm=="three":
                    ctx=initial[idx]
                    errs=[]
                    for j in range(3):
                        nxt=reader(ctx,a[idx,:j+1],w,b)
                        errs.append((nxt-x[idx,j+1]).square().mean())
                        ctx=torch.cat([ctx,nxt[:,None]],1)
                    loss=loss+torch.stack(errs).mean()
                elif arm in fits:
                    inp,y=fits[arm]
                    loss=loss+(F.linear(inp[idx],w,b)-y[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w,b],1.,error_if_nonfinite=True)
                opt.step()
            seconds=time.perf_counter()-tick
            pack["arms"].setdefault(arm,[]).append(dict(seed=seed,seconds=seconds,mse=evaluate(w,b)))
        print("path",task,seed,flush=True)
    (HERE/f"path-repair-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task,"--solve" in sys.argv)
