"""Which components of a single native error survive the next transition?

Estimate a local read subspace with random vector-Jacobian products. The
following frame and task labels never enter this estimate. Compare two
equal-length removals from the same model error against real future frames.
"""
import json
import numpy as np
import torch
from innovation_audit import HERE,ROOT,TASKS,model_for
from innovation_horizon import FIELD,readout,transform


def read(task,split):
    with np.load(ROOT/split/task/"observations.npz") as f:
        z=torch.from_numpy(f["anchors"])
        n=len(z)
        a=torch.tensor((f["actions"]-f["mean"])/f["sd"],dtype=torch.float32).reshape(n,5,-1)
        y=f[FIELD[task]][2*n:8*n].reshape(n,6,-1)
        return z,a,f["eps"],transform(task,y)


def local_basis(advance,x,probes):
    point=x.detach().requires_grad_(True)
    y=advance(point)
    grad=[]
    for v in probes:
        grad.append(torch.autograd.grad(y,point,grad_outputs=v.expand_as(y),retain_graph=True)[0].detach())
    directions=torch.stack(grad,dim=1)
    return torch.linalg.svd(directions,full_matrices=False)[2][:,:8].transpose(1,2)


def orthoproject(x,basis):
    return (basis@(basis.transpose(1,2)@x.unsqueeze(-1))).squeeze(-1)


def measure(m,z,u,physical,probes,w,b,scale,controls=None):
    ac=m.action_encoder(u).detach()
    rows=[]
    for j in (2,3):
        actual=z[:,j]
        err=m.predict(z[:,j-2:j],ac[:,j-2:j])[:,-1].detach()-actual
        def advance(x):
            ctx=torch.cat((z[:,j-2:j],x[:,None]),dim=1)
            return m.predict(ctx,ac[:,j-2:j+1])[:,-1]
        basis=local_basis(advance,actual,probes)
        def components(base):
            along=orthoproject(err,base)
            orth=err-along
            mag=torch.minimum(along.norm(dim=-1,keepdim=True),orth.norm(dim=-1,keepdim=True))
            return along,orth,along*mag/along.norm(dim=-1,keepdim=True).clamp_min(1e-10),orth*mag/orth.norm(dim=-1,keepdim=True).clamp_min(1e-10)
        with torch.no_grad():
            along,orth,da,db=components(basis)
            torch.testing.assert_close(da.norm(dim=-1),db.norm(dim=-1))
            # Equal step lengths also remove equal power only if the projection
            # norms match. Use another pair whose remaining squared errors match.
            power=torch.minimum(along.square().sum(-1,keepdim=True),orth.square().sum(-1,keepdim=True))
            def erase(v):
                norm2=v.square().sum(-1,keepdim=True).clamp_min(1e-12)
                return v*(1-(1-power/norm2).clamp_min(0).sqrt())
            ea,eb=erase(along),erase(orth)
            torch.testing.assert_close((err-ea).norm(dim=-1),(err-eb).norm(dim=-1))
            _,_,pa,pb=components(basis.roll(1,0))
            anchor=advance(actual)
            def energy(v):
                return v.double().square().mean(-1).numpy()
            parts=dict(input_share=energy(along)/energy(err),
                       dynamic_along=energy(advance(actual+along)-anchor),
                       dynamic_orth=energy(advance(actual+orth)-anchor))
            for name,mid in (("native",actual+err),("oracle",actual),("read_removed",actual+err-da),("other_removed",actual+err-db),
                             ("eq_read",actual+err-ea),("eq_other",actual+err-eb),
                             ("placebo_read",actual+err-pa),("placebo_other",actual+err-pb)):
                out=advance(mid)
                parts[name]=energy(out-z[:,j+1])
                if w is not None:
                    decoded=out.double()@w if w.ndim==2 else torch.einsum("nd,ndk->nk",out.double(),w)
                    parts["phys_"+name]=energy(decoded+b-torch.from_numpy(physical[:,j+1])/scale)
            if controls is not None:
                candidates={"local":basis,"foreign":basis.roll(1,0),
                            **{k:v[None].expand(len(z),-1,-1) for k,v in controls.items()}}
                # Exactly the same removable input energy across all subspaces
                # and both sides, separately for each native transition.
                comp={k:components(base)[:2] for k,base in candidates.items()}
                power=torch.stack([v.square().sum(-1,keepdim=True) for ab in comp.values() for v in ab]).amin(0)
                for k,ab in comp.items():
                    for side,v in zip(("high","rest"),ab):
                        edit=erase(v)
                        torch.testing.assert_close((err-edit).square().sum(-1),
                            err.square().sum(-1)-power[:,0],atol=2e-5,rtol=1e-5)
                        out=advance(actual+err-edit)
                        parts[k+"_"+side]=energy(out-z[:,j+1])
                # An input statistic alone cannot reveal whether two interventions
                # with equal residual MSE yield different real output errors.
                parts["common_fraction"]=power[:,0].double().numpy()/(energy(err)*err.shape[-1])
            rows.append(parts)
    return {k:np.stack([v[k] for v in rows],axis=1).mean(1).tolist() for k in rows[0]}


def run(task):
    panels=[read(task,s) for s in ("timing","replication")]
    ids=np.concatenate([p[2] for p in panels])
    w,b,scale,n=readout(task,set(ids//101 if task=="pusht" else ids))
    m=model_for(task,panels[0][1].shape[-1]//5).requires_grad_(False)
    gen=torch.Generator().manual_seed(711903)
    probes=torch.randn(24,192,generator=gen)
    rows=[measure(m,z,u,physical,probes,*map(torch.from_numpy,(w,b,scale))) for z,u,ids,physical in panels]
    rng=np.random.default_rng(99823)
    weights=np.hstack([np.vstack([np.ones(len(p[2])),rng.multinomial(len(p[2]),np.full(len(p[2]),1/len(p[2])),4000)]) for p in panels])
    def total(k):
        return weights@np.concatenate([r[k] for r in rows])
    def ci(x):
        return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    stats={"input_share":ci(total("input_share")/len(ids)),
           "transport_share":ci(total("dynamic_along")/(total("dynamic_along")+total("dynamic_orth")))}
    for k in ("","phys_"):
        for category,a,b in (("equal_length","read_removed","other_removed"),("equal_mse","eq_read","eq_other"),("foreign","placebo_read","placebo_other"),("oracle","oracle","native")):
            stats[k+category]=ci(1-total(k+a)/total(k+b))
    (HERE/f"transport-{task}.json").write_text(json.dumps(dict(stats=stats,rows=rows)))
    print(task,stats,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task)
