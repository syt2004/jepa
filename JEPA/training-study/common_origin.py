"""Use two achieved prefixes to train one translation shared by every candidate from a history."""
import json
import sys
import torch
import numpy as np
from method_pilot import HERE,SEEDS
from trace_offset import assemble,test_sets
from motion_train import choose
from anchored_radius import compute,branch,predictions


def fit(history,moment,radial,train,val,queries):
    x=history[train]
    mean=x.mean(0)
    scale=(x-mean).square().sum(1).mean().clamp_min(1e-12).sqrt()
    def design(h):
        return torch.cat(((h-mean)/scale,torch.ones((len(h),1),dtype=h.dtype)),1)
    a=design(x)
    d=moment[train]
    gram=(a@a.T)*(d@d.T)
    eigen,U=torch.linalg.eigh(gram)
    rhs=U.T@radial[train]
    best=None
    for lam in (.001,.01,.1,1.,10.):
        alpha=U@(rhs/(eigen.clamp_min(0)+lam*gram.diag().mean().clamp_min(1e-12)))
        w=(a.T*alpha[None])@d
        v=(moment[val]*(design(history[val])@w)).sum(1)
        s=((v*radial[val]).sum()/v.square().sum().clamp_min(1e-15)).clamp(0,1)
        loss=float((s*v-radial[val]).square().mean())
        if best is None or loss<best[0]:
            best=(loss,s*w)
    return [design(q)@best[1] for q in queries]


@torch.no_grad()
def run(task):
    m,z,u,ids,H,E,F,R=assemble(task)
    act=m.action_encoder(u)
    past=z[:,:2]
    one=m.predict(past,act[:,:2])[:,-1].double()
    _,two,_=compute(m,past,act)
    y1,y2=z[:,2].double(),z[:,3].double()
    o=past[:,-1].double()
    norm=lambda p:(p-o).square().mean(1)
    r=(norm(y2)-norm(two))-(norm(y1)-norm(one))
    d=2*(two-one)/one.shape[1]
    h=past.flatten(1).double()
    sets=test_sets(task,set(ids))
    panels={"primary":sets["natural"],**{"fork_"+k:v for k,v in sets.items()}}
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as f:
            panels["confirmation"]=(f["ids"].tolist(),*(torch.from_numpy(f[k]) for k in ("pre","prefix","branches","end")),f["dist"])
    tests=[branch(m,task,p,k=="confirmation",k.startswith("fork_")) for k,p in panels.items()]
    qs=[(p[1][:,:2] if k.startswith("fork_") else p[1][:,1:]).flatten(1).double() for k,p in panels.items()]
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    result={"ids":{k:v[0] for k,v in panels.items()},"splits":{}}
    for seed in SEEDS:
        idx=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val=groups[idx[:80]].flatten(),groups[idx[80:]].flatten()
        wrong=r.clone()
        for v in (train,val):
            wrong[v]=wrong[v].roll(3,0)
        choices={"origin":fit(h,d,r,train,val,qs),"wrong":fit(h,d,wrong,train,val,qs),
                 "constant":fit(h[:,:1]*0,d,r,train,val,[q[:,:1]*0 for q in qs]),
                 "mean_error":predictions(h,(y1-one+y2-two)/2,train,val,qs)}
        arr={"train":ids[idx[:80]].tolist(),"cal":ids[idx[80:]].tolist(),"arms":{}}
        for i,(panel,_) in enumerate(panels.items()):
            _,_,native,dist,_,p,y,base=tests[i]
            for name,shift in [("native",torch.zeros_like(y[:,0])),*((k,v[i]) for k,v in choices.items())]:
                moved=p+shift[:,None]
                cost=(moved[:,:,None]-y[:,None]).square().mean(-1)
                change=cost-native
                # Double centering removes separate action/goal intercepts.
                interaction=change-change.mean(1,keepdim=True)-change.mean(2,keepdim=True)+change.mean((1,2),keepdim=True)
                assert interaction.abs().max()<1e-9
                got,best=choose(cost.numpy(),dist,True)
                arr["arms"].setdefault(name,{})[panel]={"regret":(got-best).mean(1).tolist()}
        result["splits"][str(seed)]=arr
    (HERE/f"common-origin-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
