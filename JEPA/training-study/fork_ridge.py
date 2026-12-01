"""A closed-form contrast regression baseline on factual, equally long same-start trajectories."""
import json
import numpy as np
import torch
from fork_switch_fit import rollout,measures
from method_pilot import HERE,model_for


def ridge(x,err,train,cal,mode):
    def center(v):
        return v-v.mean(1,keepdim=True)
    X=x[train]
    Y=err[train]
    if mode=="contrast":
        X,Y=center(X),center(Y)
    else:
        X,Y=X-X.mean((0,1)),Y-Y.mean((0,1))
    X,Y=X.flatten(0,1),Y.flatten(0,1)
    u,s,v=torch.linalg.svd(X,full_matrices=False)
    rhs=u.T@Y
    best=None
    for lam in (.0001,.001,.01,.1,1.,10.):
        w=v.T@((s/(s.square()+lam*s.square().mean().clamp_min(1e-10)))[:,None]*rhs)
        if mode=="contrast":
            change=center(x)@w
            target=center(err[cal])
        else:
            change=(x-x[train].mean((0,1)))@w+err[train].mean((0,1))
            target=err[cal]
        step=((change[cal]*target).sum()/change[cal].square().sum().clamp_min(1e-16)).clamp(0,1)
        loss=float((step*change[cal]-target).square().mean())
        if best is None or loss<best[0]:
            best=(loss,step*change,float(step),lam)
    return best[1:]


@torch.no_grad()
def main():
    with np.load(HERE/"logged-forks-pusht.npz") as f:
        start,end,act=[torch.from_numpy(f[k]) for k in ("start","end","actions")]
        ids,dist,hashes=f["groups"],f["dist"],f["hashes"]
    split=np.random.default_rng(2112701).permutation(len(ids))
    train,cal,test=split[85:],split[60:85],split[:60]
    m=model_for("pusht",2).eval().requires_grad_(False)
    F,p=rollout(m,start[:,:1].expand_as(start),act)
    e=end.double()-p.double()
    # One linear output in all arms; controls test whether the last layer
    # retained useful differences, or whether the raw plan has additional information.
    def unit(x):
        x=x.double()
        return (x-x[train].mean((0,1)))/x[train].std((0,1)).clamp_min(1e-5)/x.shape[-1]**.5
    phi=unit(F)
    u=unit(act.flatten(2))
    bank={"hidden":phi,"actions":u,"joint":torch.cat((phi,u),-1)}
    out={"test":ids[test].tolist(),"rows":{"native":measures(p[test],end[test],dist[test],hashes[test])}}
    for k,x in bank.items():
        for mode in ("ordinary","contrast"):
            change,s,l=ridge(x,e,train,cal,mode)
            pm=p.double()+change
            result=measures(pm[test],end[test],dist[test],hashes[test])
            result.update(scale=s,penalty=l)
            out["rows"][k+"_"+mode]=result
    (HERE/"fork-ridge-pusht.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
