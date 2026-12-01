"""Fit action-order corrections from factual endpoints and test on genuinely exchanged action blocks."""
import json
import sys
import numpy as np
import torch
from torch import nn
from method_pilot import HERE, ROOT, model_for, panel
from motion_train import measure


class PairFit:
    def __init__(self, h, a, b):
        self.h,self.a,self.b=(v.double() for v in (h,a,b))
        self.hs=torch.pdist(self.h).square().median().clamp_min(1e-12)
        self.us=torch.pdist(torch.cat([self.a,self.b])).square().median().clamp_min(1e-12)

    def kernels(self,h,a,b):
        h,a,b=(v.double() for v in (h,a,b))
        rbf=lambda x,y,s:(-torch.cdist(x,y).square()/s).exp()
        state=1+rbf(h,self.h,self.hs)
        same=rbf(a,self.a,self.us)*rbf(b,self.b,self.us)
        flip=rbf(a,self.b,self.us)*rbf(b,self.a,self.us)
        return state*(1+.5*(same+flip)), state*(.5*(same-flip))

    def fit(self,y,scale,mode):
        even,odd=self.kernels(self.h,self.a,self.b)
        gram=odd if mode=="unadjusted" else even+odd
        scale=scale*gram.diagonal().mean().clamp_min(1e-14)
        self.coef=torch.linalg.solve(gram+scale*torch.eye(len(gram),dtype=gram.dtype),y.double())
        return self

    def value(self,h,a,b,mode):
        even,odd=self.kernels(h,a,b)
        if mode in ("full","direct"):
            kernel=even+odd
        elif mode=="even":
            kernel=even
        else:
            kernel=odd
        return (kernel@self.coef).float()


class Corrected(nn.Module):
    def __init__(self,base,fit,mode):
        super().__init__()
        self.base,self.fit,self.mode=base,fit,mode
        self.action_encoder=nn.Identity()

    def predict(self,h,u):
        raw=self.base.predict(h,self.base.action_encoder(u))
        if h.shape[1]<2 or self.mode=="native":
            return raw
        z=h[:,:-1]
        correction=self.fit.value(z.flatten(0,1),u[:,:-1].flatten(0,1),u[:,1:].flatten(0,1),self.mode).reshape_as(z)
        return torch.cat([raw[:,:1],(z if self.mode=="direct" else raw[:,1:])+correction],1)


@torch.no_grad()
def order_scores(base,trained,mode,src,tag,task):
    with np.load(HERE/f"order-{tag}-{task}.npz") as f:
        np.testing.assert_array_equal(f["ids"],src["ids"])
        cmds,ys,mid=(torch.from_numpy(f[k]) for k in ("actions","end","middle"))
        gap=f["distance"].tolist()
    pre=torch.from_numpy(src["pre"])[:,1:]
    old=torch.from_numpy(src["prefix"])[:,-1:]
    ends={key:[] for key in ("native","true_middle","end_only","rollout")}
    for j in range(2):
        a,b=cmds[:,j:j+1],cmds[:,1-j:2-j]
        first=torch.cat([old,a],1)
        second=torch.cat([first,b],1)
        def native(h,u):
            return base.predict(h,base.action_encoder(u))[:,-1:]
        m=native(pre,first)
        history=lambda center:torch.cat([pre,center],1)
        p=native(history(m),second)[:,0]
        ends["native"].append(p)
        ends["true_middle"].append(native(history(mid[:,j:j+1]),second)[:,0])
        ends["end_only"].append(trained.predict(history(m),second)[:,-1])
        middle=trained.predict(pre,first)[:,-1:]
        ends["rollout"].append(trained.predict(history(middle),second)[:,-1])
    truth=(ys[:,0]-ys[:,1]).double()
    rows={}
    for key,preds in ends.items():
        p=torch.stack(preds,1).double()
        err=p-ys
        rows[key]={"order":(err[:,0]-err[:,1]).square().sum(1).tolist(),
                   "center":err.mean(1).square().sum(1).tolist(),"mse":err.square().mean((1,2)).tolist()}
    if mode=="even":
        np.testing.assert_allclose(rows["native"]["order"],rows["end_only"]["order"],rtol=1e-5,atol=4e-5)
    return {"gap":gap,"energy":truth.square().sum(1).tolist(),"scores":rows}


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    base=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    cmds=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    act=base.action_encoder(cmds)
    def predict(h,a):
        return torch.cat([base.predict(v,w)[:,-1:] for v,w in zip(h.split(48),a.split(48))])
    mid=predict(x[:,:2],act[:,:2])
    endpoint=predict(torch.cat([x[:,:2],mid],1),act)[:,0]
    residual=x[:,3]-endpoint
    split=np.random.default_rng(41873).permutation(len(ids))
    v,tr=[np.concatenate([3*s+j for j in range(3)]) for s in (split[:24],split[24:])]
    h,a,b=x[:,1],cmds[:,1],cmds[:,2]
    modes=("native","odd","even","full","unadjusted","shuffled","direct")
    pack={"train":ids.tolist(),"validation":ids[split[:24]].tolist(),"arms":{},"ids":{}}
    held=panel(task,HERE/f"fresh-{task}.npz")
    panels={}
    for tag,filename in (("primary","choice-branches"),("repeat","segment-validation-branches")):
        if (HERE/f"order-{tag}-{task}.npz").exists():
            with np.load(HERE/f"{filename}-{task}.npz") as f:
                panels[tag]=dict(f)
            pack["ids"][tag]=panels[tag]["ids"].tolist()
            assert not set(pack["ids"][tag])&set(ids)
    assert "primary" in panels and (task!="tworooms" or "repeat" in panels)
    assert held[2].tolist()==pack["ids"]["primary"]
    for mode in modes:
        y=x[:,3]-h if mode=="direct" else residual
        fitmode="unadjusted" if mode=="unadjusted" else "full"
        scales=(.001,.01,.1,1.,10.,100.)
        def outcomes(indices):
            yy=y[indices]
            if mode=="shuffled":
                # tr and v contain one group of episodes per temporal offset.
                yy=yy.reshape(3,-1,yy.shape[-1]).roll(1,1).reshape_as(yy)
            return yy
        fit=PairFit(h[tr],a[tr],b[tr])
        selection=[]
        for scale in scales:
            fit.fit(outcomes(tr),scale,fitmode)
            pred=fit.value(h[v],a[v],b[v],fitmode)
            selection.append(float((pred-outcomes(v)).square().mean()))
        scale=scales[int(np.argmin(selection))]
        fit=PairFit(h,a,b)
        label=y if mode!="shuffled" else y.reshape(len(ids),3,-1).roll(1,0).reshape_as(y)
        fit.fit(label,scale,fitmode)
        model=Corrected(base,fit,mode).eval()
        row={"ridge":scale,"validation":selection,"order":{}}
        for tag,src in panels.items():
            row["order"][tag]=order_scores(base,model,mode,src,tag,task)
        row["general"]=measure(model,panels["primary"],held,task)
        pack["arms"][mode]=row
    (HERE/f"order-fit-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
