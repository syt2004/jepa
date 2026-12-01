"""Calibrate what a real middle frame teaches about mean endpoints and their order contrast."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from order_train import Corrected,order_scores
from motion_train import measure


def coefficients(d,e):
    numerator=(d.double()*e.double()).sum()
    return float(numerator/d.double().square().sum().clamp_min(1e-14))


def mate_indices(h,a,b,episode,mode):
    def distance(x,y):
        m=torch.cdist(x.double(),y.double()).square()
        return m/m.median().clamp_min(1e-15)
    state=distance(h,h)
    if mode=="reverse":
        raw=distance(a,b)
        state=state+.5*(raw+raw.T)
    elif mode=="random":
        r=torch.rand(state.shape,generator=torch.Generator().manual_seed(7013),dtype=state.dtype)
        state=r+r.T
    state.masked_fill_(episode[:,None]==episode[None],torch.inf)
    return state.argmin(1)


def calibrate(d,e,mate):
    return (coefficients((d+d[mate])/2,(e+e[mate])/2),
            coefficients((d-d[mate])/2,(e-e[mate])/2))


def mix(delta,alpha,beta):
    center=delta.mean(1,keepdim=True)
    return alpha*center+beta*(delta-center)


def run(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    def feat(h,cmd):
        aa=model.action_encoder(cmd)
        out=[]
        for v,a in zip(h.split(48),aa.split(48)):
            hid=model.predictor(v,a)
            out.append(model.pred_proj.net[:-1](hid.flatten(0,1)).reshape(len(v),v.shape[1],-1))
        return torch.cat(out)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    cmd=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    clean_feat=feat(x[:,:3],cmd)
    middle=head(clean_feat[:,1:2])
    pfeat=feat(torch.cat([x[:,:2],middle],1),cmd)[:,-1]
    p=head(pfeat)
    delta=head(clean_feat[:,-1])-p
    err=x[:,3]-p
    episode=torch.arange(len(x))//3
    modes=("single","reverse","state","random")
    def params(ix,mode):
        if mode=="single":
            t=coefficients(delta[ix],err[ix])
            return t,t
        match=mate_indices(x[ix,1],cmd[ix,1],cmd[ix,2],episode[ix],mode)
        return calibrate(delta[ix],err[ix],match)
    full={mode:params(torch.arange(len(x)),mode) for mode in modes}
    folds=np.array_split(np.random.default_rng(38903).permutation(len(ids)),4)
    signals={k:torch.empty_like(p) for k in (*modes,"raw")}
    signals["raw"]=delta
    for group in folds:
        tr=torch.from_numpy((np.setdiff1d(np.arange(len(ids)),group)[:,None]*3+np.arange(3)).flatten())
        va=torch.from_numpy((group[:,None]*3+np.arange(3)).flatten())
        for mode in modes:
            alpha,beta=params(tr,mode)
            match=mate_indices(x[va,1],cmd[va,1],cmd[va,2],episode[va],mode)
            pair=torch.stack([delta[va],delta[va][match]],1)
            signals[mode][va]=mix(pair,alpha,beta)[:,0]
    panels={}
    for tag,stem in (("primary","choice-branches"),("repeat","segment-validation-branches"),("external","order-external")):
        if (HERE/f"{stem}-{task}.npz").exists():
            with np.load(HERE/f"{stem}-{task}.npz") as f:
                panels[tag]=dict(f)
    archive={"train":ids.tolist(),"test":{k:d["ids"].tolist() for k,d in panels.items()},
             "coefficients":full,"oracle":{},"arms":{}}
    for tag,src in panels.items():
        assert not set(src["ids"])&set(ids)
        with np.load(HERE/f"order-{tag}-{task}.npz") as f:
            np.testing.assert_array_equal(f["ids"],src["ids"])
            actions,y,real=[torch.from_numpy(f[k]) for k in ("actions","end","middle")]
        h=torch.from_numpy(src["pre"])[:,1:]
        prefix=torch.from_numpy(src["prefix"])[:,-1:]
        pp,qq=[],[]
        for j in (0,1):
            first=torch.cat([prefix,actions[:,j:j+1]],1)
            second=torch.cat([first,actions[:,1-j:2-j]],1)
            mid=head(feat(h,first))[:,-1:]
            for v,ls in ((mid,pp),(real[:,j:j+1],qq)):
                ls.append(head(feat(torch.cat([h,v],1),second)[:,-1]))
        start=torch.stack(pp,1).double()
        diff=torch.stack(qq,1).double()-start
        true=y.double()-start
        rec={"gain":{},"gap":src["distance"].tolist() if tag=="external" else None,
             "best":[coefficients(diff.mean(1),true.mean(1)),coefficients(diff[:,0]-diff[:,1],true[:,0]-true[:,1])]}
        for mode,(alpha,beta) in {"native":(0.,0.),"raw":(1.,1.),**full}.items():
            error=start+mix(diff,alpha,beta)-y
            rec["gain"][mode]={"center":error.mean(1).square().sum(1).tolist(),
                               "order":(error[:,0]-error[:,1]).square().sum(1).tolist(),
                               "endpoint":error.square().mean((1,2)).tolist()}
        archive["oracle"][tag]=rec
    held=panel(task,HERE/f"fresh-{task}.npz")
    wrapper=Corrected(model,None,"native")
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed+315)
        batches=[]
        for _ in range(48):
            eps=torch.randperm(len(ids),generator=rng)[:16]
            batches.append(3*eps+torch.randint(3,(16,),generator=rng))
        for mode in ("two","raw","single","reverse","random"):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                one=head(clean_feat[ix])
                out=head(pfeat[ix])
                loss=(one-x[ix,1:]).square().mean()+(out-x[ix,3]).square().mean()
                if mode!="two":
                    loss=loss+(out-(p[ix]+signals[mode][ix])).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            head.requires_grad_(False)
            rec={"order":{},"general":measure(wrapper,panels["primary"],held,task)}
            for tag,src in panels.items():
                rec["order"][tag]=order_scores(model,wrapper,"native",src,tag,task)["scores"]["rollout"]
            archive["arms"].setdefault(mode,{})[str(seed)]=rec
    (HERE/f"order-teacher-{task}.json").write_text(json.dumps(archive,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
