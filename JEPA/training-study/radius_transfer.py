"""Can the least translation that explains one menu's true radial costs transfer to new actions?"""
import json
import sys
import numpy as np
import torch
from anchored_radius import branch
from trace_offset import assemble,test_sets
from method_pilot import HERE
from motion_train import choose


@torch.no_grad()
def run(task):
    m,_,_,ids,*_=assemble(task)
    sets=test_sets(task,set(ids))
    panels=[sets[k] for k in ("natural","shared")]
    assert panels[0][0]==panels[1][0]
    for i in (1,2):
        torch.testing.assert_close(panels[0][i],panels[1][i])
    tests=[branch(m,task,p,immediate=True) for p in panels]
    ctr=lambda v:v-v.mean(1,keepdim=True)
    out={"ids":panels[0][0],"directions":{}}
    for src,dst in ((0,1),(1,0)):
        _,_,_,_,oracle,p,_,_=tests[src]
        design=2*ctr(p)/p.shape[-1]
        b=ctr(oracle)
        # Centering introduces one zero singular value; use the minimal-norm solution.
        t=(torch.linalg.pinv(design,rtol=1e-9)@b[:,:,None])[:, :,0]
        fit=(design*t[:,None]).sum(-1)
        # Tune a stable fit on source actions alone. Each inner fit includes its own
        # unpenalized intercept because the base action cost level is unidentifiable.
        def ridge(source, labels, l):
            A=ctr(source)
            B=ctr(labels)
            U,S,V=torch.linalg.svd(A,full_matrices=False)
            strength=(S[:,:1].square()*l).clamp_min(1e-16)
            return (V.transpose(1,2)@((S/(S.square()+strength))*(U.transpose(1,2)@B[:,:,None])[:,:,0])[:,:,None])[:,:,0]
        bank,losses=[],[]
        for lam in (.001,.01,.1,1.,10.):
            bank.append(ridge(design,b,lam))
            errors=[]
            for j in range(design.shape[1]):
                ix=torch.arange(design.shape[1])!=j
                x,truth=design[:,ix],b[:,ix]
                w=ridge(x,truth,lam)
                estimate=((design[:,j]-x.mean(1))*w).sum(-1)+truth.mean(1)
                errors.append((estimate-b[:,j]).square())
            losses.append(torch.stack(errors,1).mean(1))
        bank.append(torch.zeros_like(t))
        losses.append((b*b).mean(1)*(b.shape[1]/(b.shape[1]-1))**2)
        chosen=torch.stack(losses,1).argmin(1)
        regularized=torch.stack(bank,1)[torch.arange(len(t)),chosen]
        _,_,cost,dist,r,q,_,_=tests[dst]
        duplicate=(panels[dst][3][:,:,None]-panels[src][3][:,None]).square().mean(-1).min(-1).values<1e-12
        slope=2*(ctr(q)*t[:,None]).sum(-1)/q.shape[-1]
        smooth=2*(ctr(q)*regularized[:,None]).sum(-1)/q.shape[-1]
        base_loss=[]
        moved_loss=[]
        after=[]
        before=[]
        ridge_loss, ridge_error=[],[]
        for i,shared in enumerate(duplicate):
            # Exclude repeated commands from BOTH tested actions and attained goals.
            keep=(~shared).numpy()
            assert keep.sum()>=3
            d=dist[i:i+1,keep][:,:,keep]
            cb=cost[i:i+1,keep][:,:,keep]
            off=slope[i,keep]
            rr=r[i,keep]
            delta=rr-off
            after.append(float((delta-delta.mean()).square().mean()))
            before.append(float((rr-rr.mean()).square().mean()))
            def regret(c):
                got,best=choose(c.numpy(),d,True)
                return float((got-best).mean())
            base_loss.append(regret(cb))
            moved_loss.append(regret(cb+off[None,:,None]))
            ridge_loss.append(regret(cb+smooth[i,keep][None,:,None]))
            diff=rr-smooth[i,keep]
            ridge_error.append(float((diff-diff.mean()).square().mean()))
        out["directions"][str(src)]={"fit_error":(fit-b).square().mean(1).tolist(),"fit_energy":b.square().mean(1).tolist(),
            "before":before,"after":after,"base":base_loss,"moved":moved_loss,"excluded":duplicate.sum(1).tolist(),
            "ridge_loss":ridge_loss,"ridge_error":ridge_error,"ridge_choice":chosen.tolist()}
    (HERE/f"radius-transfer-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
