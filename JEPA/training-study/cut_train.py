"""A cross-fitted two-block shortcut exposes which endpoint error changes with the model's cut."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from order_train import PairFit,Corrected,order_scores
from motion_train import measure


def windows(z,u):
    return (z.unfold(1,4,1).transpose(2,3).flatten(0,1),
            u.unfold(1,3,1).transpose(2,3).flatten(0,1))


@torch.no_grad()
def shortcut(z,u):
    h=z[:,:-2].flatten(0,1)
    a,b=u[:,:-1].flatten(0,1),u[:,1:].flatten(0,1)
    model=PairFit(h,a,b)
    model.fit(z[:,2:].flatten(0,1)-h,.1,"full")
    return lambda s,p,q:s+model.value(s,p,q,"full")


def run(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    def features(h,raw):
        out=[]
        for v,a in zip(h.split(48),raw.split(48)):
            hidden=model.predictor(v,model.action_encoder(a))
            w=model.pred_proj.net[:-1](hidden.flatten(0,1))
            out.append(w.reshape(len(v),v.shape[1],-1))
        return torch.cat(out)
    def single(s,a):
        return head(features(s[:,None],a[:,None]))[:,0]
    @torch.no_grad()
    def paths(x,cmd,g):
        a,b,c=cmd.unbind(1)
        start=x[:,0]
        first=single(start,a)
        ab=g(start,a,b)
        left=single(ab,c)
        right=g(first,b,c)
        roll=torch.cat([start[:,None],first[:,None]],1)
        two=head(features(roll,cmd[:,:2])[:,-1:])
        final=features(torch.cat([roll,two],1),cmd)[:,-1]
        native=head(final)
        return {"cut":left-right,"average":.5*(left+right)-native,"left":left,"right":right,"native":native,
                "ab":ab,"first":first,"final":final}
    x,raw=windows(z,u)
    clean=features(x[:,:3],raw)
    train={}
    partition=np.array_split(np.random.default_rng(50317).permutation(len(ids)),4)
    for group in partition:
        keep=np.setdiff1d(np.arange(len(ids)),group)
        assert not set(ids[group])&set(ids[keep])
        ix=(group[:,None]*3+np.arange(3)).flatten()
        d=paths(x[ix],raw[ix],shortcut(z[keep],u[keep]))
        for k,v in d.items():
            if k not in train:
                train[k]=torch.empty((len(x),*v.shape[1:]),dtype=v.dtype)
            train[k][ix]=v
    g=shortcut(z,u)
    held=panel(task,HERE/f"fresh-{task}.npz")
    tv,tc=windows(held[0],held[1])
    test=paths(tv,tc,g)
    assert not set(ids)&set(held[2])
    error=tv[:,3]-test["native"]
    def episode(values):
        return values.reshape(len(held[2]),-1).mean(1).tolist()
    stat={"native":episode(error.square()),"energy":episode((tv[:,3]-tv[:,0]).square()),
          "gap":episode(test["cut"].square()),"left":episode((tv[:,3]-test["left"]).square()),
          "right":episode((tv[:,3]-test["right"]).square()),"directions":{}}
    for k,d in (("cut",test["cut"]),("average",test["average"]),("wrong",test["cut"].roll(3,0)),("motion",tv[:,3]-tv[:,0])):
        projected=(F.normalize(d,dim=-1)*error).sum(-1,keepdim=True)*F.normalize(d,dim=-1)
        stat["directions"][k]=episode(projected.square())
    panels={}
    for tag,name in (("primary","choice-branches"),("repeat","segment-validation-branches")):
        if (HERE/f"{name}-{task}.npz").exists():
            with np.load(HERE/f"{name}-{task}.npz") as f:
                panels[tag]=dict(f)
    assert panels["primary"]["ids"].tolist()==held[2].tolist()
    wrapper=Corrected(model,None,"native")
    pack={"train":ids.tolist(),"folds":[ids[group].tolist() for group in partition],
          "test":{k:d["ids"].tolist() for k,d in panels.items()},"cut_audit":stat,"arms":{}}
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed+315)
        batches=[]
        for _ in range(48):
            eps=torch.randperm(len(ids),generator=rng)[:16]
            batches.append(eps*3+torch.randint(3,(16,),generator=rng))
        for arm in ("three","cut","average","wrong","scaled"):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                one=head(clean[ix])
                out=head(train["final"][ix])
                r=out-x[ix,3]
                loss=(one-x[ix,1:]).square().mean()+r.square().mean()
                if arm!="three":
                    direction=train["cut" if arm in ("wrong","scaled") else arm][ix]
                    if arm=="wrong":
                        direction=direction.roll(1,0)
                    unit=F.normalize(direction,dim=-1)
                    grad=(unit*r.detach()).sum(1,keepdim=True)*unit
                    if arm=="scaled":
                        grad=F.normalize(r.detach(),dim=-1)*grad.norm(dim=-1,keepdim=True)
                    loss=loss+2*(out*grad).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            head.requires_grad_(False)
            row={"order":{},"general":measure(wrapper,panels["primary"],held,task)}
            for tag,data in panels.items():
                row["order"][tag]=order_scores(model,wrapper,"native",data,tag,task)["scores"]["rollout"]
            pack["arms"].setdefault(arm,{})[str(seed)]=row
    (HERE/f"cut-fit-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
