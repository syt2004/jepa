"""Profile a single early correction across all of its descendants in one logged rollout."""
import json
import sys
import numpy as np
import torch
from trace_offset import assemble,evaluate,test_sets
from method_pilot import HERE,SEEDS
from rollout_loss import early_correction as inherited


def exact_fits(H,E,F,R,T,fit,val):
    # Eliminate the shared readout first, then fit one scalar per training window.
    N=len(fit)
    X=torch.cat([H[fit],F[fit]],0).flatten(0,1)
    Y=torch.cat([E[fit],R[fit]],0).flatten(0,1)
    s,U=torch.linalg.eigh(X@X.T)
    s=s.clamp_min(0)
    scale=H[fit].square().sum(-1).mean()
    correlated=T[fit].contiguous()
    patterns={"inherited":correlated,"constant":correlated[:,:1].expand_as(correlated).contiguous(),
              "wrong":correlated.roll(3,0),"reverse_time":correlated.flip([1])}
    # Templates are normalized because a separate unrestricted scalar multiplies each one.
    patterns={k:v/v.norm(dim=(1,2),keepdim=True).clamp_min(1e-14) for k,v in patterns.items()}
    products={k:(v.flatten(0,1)@v.flatten(0,1).T) for k,v in patterns.items()}
    selections={}
    for penalty in (.01,.1,1.,10.):
        lam=penalty*scale
        normal_inv=(U/(s+lam))@U.T
        residual_op=lam*normal_inv
        res_y=residual_op@Y
        active=residual_op[3*N:,3*N:]
        dual=normal_inv@Y
        gram_to_val=F[val]@X.T
        for mode in ("ordinary",*patterns):
            if mode=="ordinary":
                solution=dual
                coeff=None
            else:
                V=patterns[mode]
                A=(active*products[mode]).reshape(N,3,N,3).sum((1,3))
                rhs=(res_y[3*N:].reshape_as(V)*V).sum((1,2))
                # A is positive definite for nonzero, unit templates and positive ridge.
                coeff=torch.linalg.solve(A+1e-12*torch.eye(N,dtype=A.dtype),rhs)
                nuisance=(coeff[:,None,None]*V).flatten(0,1)
                solution=dual-normal_inv[:,3*N:]@nuisance
                fitted_res=lam*solution[3*N:]
                stationarity=(fitted_res.reshape_as(V)*V).sum((1,2)).abs().max()
                assert stationarity<1e-6
            pred=gram_to_val@solution
            alpha=((pred*R[val]).sum()/pred.square().sum().clamp_min(1e-15)).clamp(0,1)
            score=float((alpha*pred-R[val]).square().mean())
            if mode not in selections or score<selections[mode][0]:
                selections[mode]=(score,penalty,float(alpha),alpha*(X.T@solution))
    return selections


@torch.no_grad()
def run(task):
    m,x,u,ids,H,E,F,R=assemble(task)
    head=m.pred_proj.net[-1]
    initial=head.weight.clone()
    a=m.action_encoder(u)
    roll=head(F.float())
    T=inherited(m.predict,x,a,roll).double()
    torch.testing.assert_close(T[:,0],R[:,0],atol=1e-6,rtol=1e-6)
    sets=test_sets(task,set(ids))
    out={"ids":{k:v[0] for k,v in sets.items()},"splits":{}}
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in SEEDS:
        p=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,val=groups[p[:80]].flatten(),groups[p[80:]].flatten()
        cases=exact_fits(H,E,F,R,T,fit,val)
        row={"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),"train_options":{},"arms":{}}
        for k,(_,lam,alpha,delta) in list(cases.items()):
            row["train_options"][k]=[lam,alpha,float(delta.norm())]
        baseline=cases["ordinary"][-1]
        cases["matched"]=(None,None,None,baseline*(cases["inherited"][-1].norm()/baseline.norm().clamp_min(1e-15)))
        for k,(_,_,_,delta) in cases.items():
            head.weight.copy_(initial+delta.T.float())
            row["arms"][k]=evaluate(m,task,sets)
        head.weight.copy_(initial)
        out["splits"][str(seed)]=row
    (HERE/f"transport-offset-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
