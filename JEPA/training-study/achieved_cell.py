"""Learn the smallest common endpoint shift consistent with one actually reached goal."""
import itertools
import json
import sys

import numpy as np
import torch

from anchored_radius import branch
from log_displacement import views,test
from method_pilot import HERE
from trace_offset import assemble
from witness_switch import pair_metrics


def shift(q,y):
    q,y=q.double(),y.double()
    d=q[:,1:]-q[:,:1]
    residual=y-q[:,0]
    rhs=(d*residual[:,None]).sum(-1)-.5*d.square().sum(-1)
    norms=d.norm(dim=-1)
    unit=d/norms.clamp_min(1e-25)[:,:,None]
    b=rhs/norms.clamp_min(1e-25)
    gram=unit@unit.transpose(1,2)
    # The factual displacement is always feasible. Enumerate active faces of a small menu.
    best=residual.clone()
    tol=1e-9*(1+residual.norm(dim=1))
    for order in range(1,len(d[0])+1):
        for active in itertools.combinations(range(d.shape[1]),order):
            a=list(active)
            w=torch.linalg.pinv(gram[:,a][:,:,a],atol=1e-12,rtol=1e-12,hermitian=True)@b[:,a,None]
            step=(unit[:,a].transpose(1,2)@w).squeeze(-1)
            ok=((unit@step[:,:,None]).squeeze(-1)+tol[:,None]>=b).all(1)
            use=ok&(step.square().sum(1)<best.square().sum(1))
            best[use]=step[use]
    best[b.max(1).values<=0]=0
    assert ((unit@best[:,:,None]).squeeze(-1)+tol[:,None]>=b).all()
    # Projection optimality: <best, residual-best> >= 0 for a feasible residual.
    assert ((best*(residual-best)).sum(1)>=-1e-7*(1+residual.square().sum(1))).all()
    denom=(d*residual[:,None]).sum(-1)
    fraction=torch.where(rhs>0,rhs/denom.clamp_min(1e-24),0.).amax(1)
    ray=fraction[:,None]*residual
    equal=residual*(best.norm(dim=-1)/residual.norm(dim=-1).clamp_min(1e-20))[:,None]
    assert (best.norm(dim=-1)<=ray.norm(dim=-1)+1e-7).all()
    return {"cell":best,"ray":ray,"matched":equal,"full":residual}


def diagnostic(q,y,dist):
    n,k=q.shape[:2]
    result={}
    for idx in range(k):
        indices=[i for i in range(k) if i!=idx]
        ordered=q[:,[idx,*indices]]
        moves=shift(ordered,y[:,idx])
        moves["wrong_goal"]=shift(ordered,y[:,idx].roll(1,0))["cell"]
        moves["native"]=torch.zeros_like(moves["cell"])
        if idx==0:
            result["active"]=[]
            result["length"]=[]
        result["active"].append((moves["cell"].norm(dim=-1)>1e-9).int().tolist())
        result["length"].append((moves["cell"].norm(dim=-1)/moves["full"].norm(dim=-1).clamp_min(1e-14)).tolist())
        for key,s in moves.items():
            p=q[:,indices]+s[:,None]
            other=y[:,indices]
            c=(p[:,:,None]-other[:,None]).square().mean(-1)
            row=pair_metrics(c.numpy(),dist[:,indices][:,:,indices])
            dest=result.setdefault(key,{"correct":np.zeros(n),"trials":np.zeros(n)})
            for field in dest:
                dest[field]+=np.asarray(row[field])
    return {k:({f:x.tolist() for f,x in v.items()} if isinstance(v,dict) else v) for k,v in result.items()}


def check_solver():
    q=torch.tensor([[[0.],[2.],[5.]],[[0.],[0.],[0.]],[[0.],[2.],[5.]]],dtype=torch.double)
    torch.testing.assert_close(shift(q,torch.tensor([[3.],[8.],[.5]]))["cell"],q.new_tensor([[2.],[0.],[0.]]))
    rng=torch.Generator().manual_seed(1001)
    q=torch.randn(32,6,5,dtype=torch.double,generator=rng)
    y=2*torch.randn(32,5,dtype=torch.double,generator=rng)
    sol=shift(q,y)["cell"]
    d=q[:,1:]-q[:,:1]
    size=d.square().sum(2)
    rhs=(d*(y-q[:,0])[:,None]).sum(2)-.5*size
    # Independent cyclic projections with Dykstra corrections.
    s=torch.zeros_like(sol)
    correction=torch.zeros_like(d)
    for _ in range(1000):
        for j in range(d.shape[1]):
            start=s+correction[:,j]
            step=((rhs[:,j]-(d[:,j]*start).sum(1))/size[:,j]).clamp_min(0)
            s=start+step[:,None]*d[:,j]
            correction[:,j]=start-s
    torch.testing.assert_close(sol,s,rtol=1e-7,atol=1e-7)
    print("Maximum difference from cyclic projection:",float((s-sol).abs().max()))


@torch.no_grad()
def run(task,seeds,diagnostic_only=False):
    m,z,u,ids,H,E,_,_=assemble(task)
    sets,plan=views(task,ids)
    out={"ids":{k:p[0] for k,p in sets.items()},"plan_ids":plan[3],"diagnostic":{},"seeds":{}}
    for name,panel in sets.items():
        _,_,_,dist,_,q,y,_=branch(m,task,panel,immediate=True)
        out["diagnostic"][name]=diagnostic(q,y,dist)
    if diagnostic_only:
        path=HERE/f"achieved-cell-{task}.json"
        full=json.loads(path.read_bytes())
        assert full["ids"]==out["ids"]
        full["diagnostic"]=out["diagnostic"]
        path.write_text(json.dumps(full,allow_nan=False))
        return
    head=m.pred_proj.net[-1]
    init=head.weight.clone()
    out["native"]=test(m,m.predict,sets,plan)
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    def save():
        (HERE/f"achieved-cell-{task}.json").write_text(json.dumps(out,allow_nan=False))
    save()
    for seed in seeds:
        rng=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=rng)
        fit=groups[order[:80]].flatten()
        held=groups[order[80:]].flatten()
        # Only the fitting episodes supply donor controls; calibration uses factual futures.
        x=z[fit]
        raw=u[fit]
        ac=m.action_encoder(raw)
        mid=m.predict(x[:,:2],ac[:,:2])[:,-1:]
        from action_moment import collect
        context=torch.cat((x[:,:2],mid),1)
        feats=collect(m,context,ac)
        pred=head(feats.float()).double()
        menu=[pred]
        for offset in (1,3,7,13,21):
            donor=raw.reshape(80,3,3,-1).roll(offset,0).reshape_as(raw)
            cmd=torch.cat([raw[:,:2],donor[:,2:]],1)
            menu.append(head(collect(m,context,m.action_encoder(cmd)).float()).double())
        menu=torch.stack(menu,1)
        moves=shift(menu,x[:,3])
        moves["wrong"]=moves["cell"].reshape(80,3,-1).roll(1,0).reshape_as(pred)
        # Same feature matrix for every fit; the third term is a detached residual label.
        # Equal weighting of the ordinary one-step and two-step block regardless of frame count.
        anchor_H=H[fit].flatten(0,1)/(3**.5)
        anchor_E=E[fit].flatten(0,1)/(3**.5)
        R=x[:,3].double()-pred
        val=z[held]
        act=m.action_encoder(u[held])
        mv=m.predict(val[:,:2],act[:,:2])[:,-1:]
        valf=collect(m,torch.cat((val[:,:2],mv),1),act)
        valr=val[:,3].double()-head(valf.float()).double()
        def fit_head(aux):
            X=torch.cat([anchor_H,feats]+([] if aux is None else [feats]))
            Y=torch.cat([anchor_E,R]+([] if aux is None else [aux]))
            s,e=torch.linalg.eigh(X@X.T)
            L=X.T@e
            rhs=e.T@Y
            targets=valf@L
            scale=feats.square().sum(-1).mean()
            best=None
            for reg in (.01,.1,1.,10.):
                coef=rhs/(s.clamp_min(0)[:,None]+reg*scale)
                mv=targets@coef
                a=((mv*valr).sum()/mv.square().sum().clamp_min(1e-24)).clamp(0,1)
                loss=float((a*mv-valr).square().mean())
                if best is None or loss<best[0]:
                    best=(loss,a*(L@coef))
            return best[1]
        row={"fit":ids[order[:80]].tolist(),"cal":ids[order[80:]].tolist(),
             "active":float((moves["cell"].norm(dim=1)>1e-9).float().mean()),"arms":{}}
        for k,aux in {"ordinary":None,"zero":torch.zeros_like(R),**moves}.items():
            head.weight.copy_(init+fit_head(aux).T.float())
            row["arms"][k]=test(m,m.predict,sets,plan)
            head.weight.copy_(init)
        out["seeds"][str(seed)]=row
        save()
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    if "--check" in sys.argv:
        check_solver()
    for task in (s for s in sys.argv[1:] if not s.startswith("--")):
        run(task,(117,941,2027),"--diagnostic-only" in sys.argv)
