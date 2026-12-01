"""Fit future supervision only inside the span of three source-predictable, fold-independent head edits."""
import itertools
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from learnable_repair import HERE,ROOT,TASKS,panel,model_for,fold_ids,ridge


def simplex_fit(response,target):
    """Exact least squares on the convex hull of the original head and three edits."""
    # response is three x samples x outputs. The native vertex has zero response.
    x=response.flatten(1).double()
    y=target.flatten().double()
    x=torch.cat([torch.zeros_like(x[:1]),x])
    gram=(x@x.T).numpy()
    rhs=(x@y).numpy()
    best,best_loss=np.array([1.,0.,0.,0.]),0.
    for size in range(1,5):
        for face in itertools.combinations(range(4),size):
            ii=list(face)
            kkt=np.zeros((size+1,size+1))
            kkt[:-1,:-1]=gram[np.ix_(ii,ii)]
            kkt[-1,:-1]=kkt[:-1,-1]=1
            a=np.linalg.lstsq(kkt,np.r_[rhs[ii],1.],rcond=None)[0][:-1]
            if min(a)<-1e-8 or abs(sum(a)-1)>1e-6:
                continue
            full=np.zeros(4)
            full[ii]=a.clip(0)
            full/=sum(full)
            value=full@gram@full-2*full@rhs
            if value<best_loss:
                best,best_loss=full,value
    return torch.from_numpy(best[1:]).float()


@torch.no_grad()
def run(task):
    ps=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in ps]) for i in (0,1))
    ids=np.concatenate([p[2] for p in ps])
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer=m.pred_proj.net[-1]
    base=torch.cat([layer.weight,layer.bias[:,None]],1)
    def feat(x,a):
        raw=m.predictor(x,a)
        return m.pred_proj.net[:-1](raw[:,-1])
    def predict_path(start,a,w):
        path=start[:,None]
        hs=[]
        for j in range(a.shape[1]):
            h=feat(path[:,-3:],a[:,max(0,j-2):j+1])
            out=F.linear(h,w[:,:-1],w[:,-1])
            path=torch.cat([path,out[:,None]],1)
            hs.append(h)
        return path[:,1:],torch.stack(hs,1)
    x=torch.stack([z[:,j:j+4] for j in range(3)],1).flatten(0,1)
    act=m.action_encoder(u)
    act=torch.stack([act[:,j:j+3] for j in range(3)],1).flatten(0,1)
    start=x[:,0]
    targets=x[:,1:]
    init,h=predict_path(start,act,base)
    err=targets-init
    folds=fold_ids(len(ids)).repeat(3)
    def edits(mask,wrong=False):
        edits=[]
        for j in range(3):
            target=err[mask,j]
            if wrong:
                target=target.reshape(-1,3,target.shape[-1]).roll(1,0).reshape_as(target)
            w,b=ridge(h[mask,j].double(),target.double(),1.)
            edits.append(torch.cat([w.T,b[:,None]],1).float())
        return torch.stack(edits)
    tick=time.perf_counter()
    response={name:torch.empty((3,*err.shape)) for name in ("recursive","direct","wrong")}
    for f in range(4):
        mask=folds==f
        d=edits(~mask)
        dwrong=edits(~mask,True)
        for k in range(3):
            response["recursive"][k,mask]=predict_path(start[mask],act[mask],base+d[k])[0]-init[mask]
            response["wrong"][k,mask]=predict_path(start[mask],act[mask],base+dwrong[k])[0]-init[mask]
            response["direct"][k,mask]=F.linear(h[mask],d[k,:,:-1],d[k,:,-1])
    coefficients={k:simplex_fit(v,err) for k,v in response.items()}
    # Same realizable head edits, scored only at the first transition.
    coefficients["one_step"]=simplex_fit(response["recursive"][:,:,0],err[:,0])
    d,dwrong=edits(np.ones(len(x),bool)),edits(np.ones(len(x),bool),True)
    weights={"native":base,"mean":base+d.mean(0)}
    for k,alpha in coefficients.items():
        weights[k]=base+(alpha[:,None,None]*(dwrong if k=="wrong" else d)).sum(0)
    for i in range(3):
        weights["horizon"+str(i+1)]=base+d[i]
    fit_seconds=time.perf_counter()-tick
    pack={"train":ids.tolist(),"coefficients":{k:v.tolist() for k,v in coefficients.items()},
          "fit_seconds":fit_seconds,"eval":{}}
    for name,f in (("primary",HERE/f"separation-holdout-{task}.npz"),("repeat",HERE/f"fresh-{task}.npz")):
        tz,ta,tids=panel(task,f)
        assert not set(tids).intersection(ids) and len(set(tids))==len(tids)
        a=m.action_encoder(ta)
        paths={k:predict_path(tz[:,0],a,w)[0] for k,w in weights.items()}
        mixed=paths["native"].clone()
        for i,alpha in enumerate(coefficients["recursive"]):
            mixed+=alpha*(paths[f"horizon{i+1}"]-paths["native"])
        test={k:(v-tz[:,1:]).square().mean(-1).T.tolist() for k,v in paths.items()}
        denom=(paths["recursive"]-paths["native"]).square().sum()
        gap=float(((mixed-paths["recursive"]).square().sum()/denom.clamp_min(1e-16)).sqrt())
        pack["eval"][name]={"ids":tids.tolist(),"mse":test,"response_relative_error":gap}
    (HERE/f"repair-span-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,coefficients["recursive"].tolist(),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in TASKS:
        run(t)
