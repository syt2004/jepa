"""Keep only prediction residual directions with negative expected first-order downstream loss change."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from order_train import Corrected,order_scores
from motion_train import measure


class OnlineSpectrum:
    def __init__(self):
        self.moment=None
        self.ranks=[]
        self.random=None

    def loss(self,predict,x,a,one,mode):
        mid=predict(x[:,:2],a[:,:2])[:,-1]
        end=predict(torch.cat([x[:,:2],mid[:,None]],1),a)[:,-1]
        e=one-x[:,1:]
        if self.moment is None or mode=="two":
            single=e.square().mean()
            self.ranks.append(0)
        else:
            ev,U=torch.linalg.eigh(self.moment)
            cutoff=torch.finfo(ev.dtype).eps*len(ev)*ev.abs().max()
            r=int((ev < -cutoff).sum())
            self.ranks.append(r)
            if self.random is None:
                self.random=torch.linalg.qr(torch.randn(U.shape,generator=torch.Generator().manual_seed(39761),
                                                        dtype=torch.double)).Q.to(U.device)
            v=(self.random[:,:r] if mode=="random" else U[:,len(ev)-r:] if mode=="opposite" else U[:,:r]).to(e)
            kept=e-(e@v)@v.T
            if mode=="uniform":
                weight=kept.detach().norm(dim=-1)/e.detach().norm(dim=-1).clamp_min(1e-12)
                single=(weight*e.square().mean(-1)).mean()
            else:
                single=kept.square().mean()
        real=x[:,2].detach().requires_grad_()
        altered=predict(torch.cat([x[:,:2].detach(),real[:,None]],1),a.detach())[:,-1]
        g,=torch.autograd.grad(.5*(altered-x[:,3].detach()).square().sum(),real)
        cross=(mid.detach()-real.detach()).double().T@g.detach().double()
        moment=(cross+cross.T)/2
        self.moment=moment if self.moment is None else self.moment+moment
        return single+(end-x[:,3]).square().mean()


def systems(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    cmds=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    a=m.action_encoder(cmds)
    return x,a,ids,m


def basis(x,a,m):
    residuals,grads=[],[]
    for xx,aa in zip(x.split(32),a.split(32)):
        with torch.no_grad():
            prediction=m.predict(xx[:,:2],aa[:,:2])[:,-1]
        real=xx[:,2].detach().requires_grad_()
        endpoint=m.predict(torch.cat([xx[:,:2],real[:,None]],1),aa)[:,-1]
        grad,=torch.autograd.grad(.5*(endpoint-xx[:,3]).square().sum(),real)
        residuals.append((prediction-real.detach()).double())
        grads.append(grad.double())
    E,G=torch.cat(residuals),torch.cat(grads)
    M=E.T@G/len(E)
    ev,U=torch.linalg.eigh(.5*(M+M.T))
    r=int((ev<0).sum())
    assert 0<r<len(ev)
    _,vec=torch.linalg.eigh(E.T@E)
    random,_=torch.linalg.qr(torch.randn(U.shape,generator=torch.Generator().manual_seed(39761),dtype=torch.double))
    projections={k:(v@v.T).float() for k,v in {"negative":U[:,:r],"opposite":U[:,-r:],
                                                  "variance":vec[:,-r:],"random":random[:,:r]}.items()}
    derivative={k:float(torch.trace(proj.double()@M)) for k,proj in projections.items()}
    np.testing.assert_allclose(derivative["negative"],float(ev[:r].sum()),rtol=2e-6)
    return projections,{"rank":r,"dimension":len(ev),"first_order":derivative}


def panels_for(task):
    src={}
    for tag,stem in (("primary","choice-branches"),("repeat","segment-validation-branches"),("external","order-external")):
        path=HERE/f"{stem}-{task}.npz"
        if path.exists():
            with np.load(path) as f:
                src[tag]=dict(f)
    return src


@torch.no_grad()
def audit(m,project,panels,task,steps=None):
    result={}
    for tag,src in panels.items():
        with np.load(HERE/f"order-{tag}-{task}.npz") as f:
            np.testing.assert_array_equal(f["ids"],src["ids"])
            real,actions,y=(torch.from_numpy(f[k]) for k in ("middle","actions","end"))
        h=torch.from_numpy(src["pre"])[:,1:]
        old=torch.from_numpy(src["prefix"])[:,-1:]
        pairs={}
        for j in (0,1):
            t=real[:,j]
            first=torch.cat([old,actions[:,j:j+1]],1)
            second=m.action_encoder(torch.cat([first,actions[:,1-j:2-j]],1))
            p=m.predict(h,m.action_encoder(first))[:,-1]
            e=p-t
            component=e@project["negative"]
            scale=component.norm(dim=1,keepdim=True)/e.norm(dim=1,keepdim=True).clamp_min(1e-12)
            shifts={k:e@proj for k,proj in project.items()}
            shifts.update(observed=torch.zeros_like(e),imagined=e,uniform=e*scale,
                          wrong=F.normalize(component.roll(1,0),dim=1)*component.norm(dim=1,keepdim=True))
            if steps is not None:
                shifts.update({f"cal_{k}":shifts[k]*t for k,t in steps.items()})
                shifts["small_negative"]=component*.01
            for k,v in shifts.items():
                out=m.predict(torch.cat([h,(t+v)[:,None]],1),second)[:,-1]
                pairs.setdefault(k,[]).append(out)
        result[tag]={}
        for k,ends in pairs.items():
            residual=torch.stack(ends,1).double()-y
            result[tag][k]={"mse":residual.square().mean((1,2)).tolist(),
                            "order":(residual[:,0]-residual[:,1]).square().sum(1).tolist()}
    return result


def calibration(task):
    x,a,ids,m=systems(task)
    tr,va=np.split(np.random.default_rng(40817).permutation(len(ids)),[80])
    rows=lambda q:(q[:,None]*3+np.arange(3)).flatten()
    proj,_=basis(x[rows(tr)],a[rows(tr)],m)
    xx,aa=x[rows(va)],a[rows(va)]
    grid=(0.,.0625,.125,.25,.5,1.)
    costs={}
    with torch.no_grad():
        for h,u in zip(xx.split(32),aa.split(32)):
            e=m.predict(h[:,:2],u[:,:2])[:,-1]-h[:,2]
            shifts={k:e@p for k,p in proj.items()}
            shifts["uniform"]=e*shifts["negative"].norm(dim=1,keepdim=True)/e.norm(dim=1,keepdim=True).clamp_min(1e-12)
            for k,v in shifts.items():
                vals=[]
                for t in grid:
                    pred=m.predict(torch.cat([h[:,:2],(h[:,2]+v*t)[:,None]],1),u)[:,-1]
                    vals.append(float((pred-h[:,3]).double().square().sum()))
                costs[k]=np.asarray(vals)+costs.get(k,0.)
    steps={k:grid[int(v.argmin())] for k,v in costs.items()}
    # Keep the same basis used to choose the step.
    panels=panels_for(task)
    out={"fit":ids[tr].tolist(),"tune":ids[va].tolist(),"steps":steps,"grid":grid,
         "costs":{k:v.tolist() for k,v in costs.items()},"order":audit(m,proj,panels,task,steps)}
    (HERE/f"useful-residual-cal-{task}.json").write_text(json.dumps(out,allow_nan=False))


def run(task,train):
    x,a,ids,m=systems(task)
    proj,meta=basis(x,a,m)
    panels=panels_for(task)
    assert all(not set(ids)&set(v["ids"]) for v in panels.values())
    pack={"train":ids.tolist(),"test":{k:v["ids"].tolist() for k,v in panels.items()},"spectrum":meta}
    if not train:
        pack["order"]=audit(m,proj,panels,task)
        (HERE/f"useful-residual-audit-{task}.json").write_text(json.dumps(pack,allow_nan=False))
        return
    held=panel(task,HERE/f"fresh-{task}.npz")
    assert held[2].tolist()==pack["test"]["primary"]
    head=m.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    def feat(h,commands):
        out=[]
        for s,b in zip(h.split(48),commands.split(48)):
            v=m.predictor(s,b)
            out.append(m.pred_proj.net[:-1](v.flatten(0,1)).reshape(len(s),s.shape[1],-1))
        return torch.cat(out)
    clean=feat(x[:,:3],a)
    pack["arms"]={}
    wrapper=Corrected(m,None,"native")
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed+315)
        batches=[]
        for _ in range(48):
            eps=torch.randperm(len(ids),generator=rng)[:16]
            batches.append(3*eps+torch.randint(3,(16,),generator=rng))
        for mode in ("two","negative","uniform","random","opposite"):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                xx=x[ix]
                out=head(clean[ix])
                e=out-xx[:,1:]
                if mode=="two":
                    single=e.square().mean()
                elif mode=="uniform":
                    rem=e.detach()-e.detach()@proj["negative"]
                    weight=rem.norm(dim=-1)/e.detach().norm(dim=-1).clamp_min(1e-12)
                    single=(weight*e.square().mean(-1)).mean()
                else:
                    single=(e-e@proj[mode]).square().mean()
                middle=torch.cat([xx[:,:2],out[:,1:2]],1)
                end=head(feat(middle,a[ix])[:,-1])
                loss=single+(end-xx[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            head.requires_grad_(False)
            rec={"general":measure(wrapper,panels["primary"],held,task),"order":{}}
            for tag,src in panels.items():
                rec["order"][tag]=order_scores(m,wrapper,"native",src,tag,task)["scores"]["rollout"]
            pack["arms"].setdefault(mode,{})[str(seed)]=rec
    (HERE/f"useful-residual-train-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (arg for arg in sys.argv[1:] if not arg.startswith("--")):
        if "--calibrate" in sys.argv:
            calibration(task)
        else:
            run(task,"--train" in sys.argv)
