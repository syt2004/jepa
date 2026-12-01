"""Use the odd part of an observed transition error as a two-step target control variate."""
import json
import sys
import numpy as np
import torch
from action_moment import collect
from method_pilot import HERE,SEEDS,panel
from trace_offset import assemble,test_sets
from anchored_radius import branch
from witness_switch import pair_metrics
from transition_plans import rank
from motion_train import choose
from reveal_innovation import predict_revision


def reflected_loss(predict,z,a,mode):
    mid=predict(z[:,:2],a[:,:2])[:,-1]
    def step(s):
        return predict(torch.cat((z[:,:2],s[:,None]),1),a)[:,-1]
    p=step(mid)
    with torch.no_grad():
        real=step(z[:,2])
        mirror=step(2*mid-z[:,2])
        odd=(real-mirror)/2
        adjust={"two":torch.zeros_like(p),"odd":odd,"full":real-p,"wrong":odd.roll(1,0)}[mode]
    return (p-(z[:,3]-adjust)).square().mean()


@torch.no_grad()
def run(task):
    m,z,u,ids,H,E,_,_=assemble(task)
    head=m.pred_proj.net[-1]
    init=head.weight.clone()
    a=m.action_encoder(u)
    mid=m.predict(z[:,:2],a[:,:2])[:,-1]
    def feat(s):
        return collect(m,torch.cat((z[:,:2],s[:,None]),1),a)
    F=feat(mid)
    p=head(F.float()).double()
    clean=head(H[:,-1].float()).double()
    mirror=head(feat(2*mid-z[:,2]).float()).double()
    odd=(clean-mirror)/2
    even=(clean+mirror)/2-p
    torch.testing.assert_close(odd+even,clean-p)
    residual=z[:,3].double()-p
    sets=test_sets(task,set(ids))
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as v:
            sets["confirmation"]=(v["ids"].tolist(),*(torch.from_numpy(v[k]) for k in ("pre","prefix","branches","end")),v["dist"])
    phy=json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
    held=panel(task,HERE/f"fresh-{task}.npz")
    def score():
        dest={}
        for name,v in sets.items():
            _,_,c,d,_,q,y,_=branch(m,task,v,name=="confirmation",False if name=="confirmation" else True)
            s=pair_metrics(c.numpy(),d)
            s["mse"]=(q-y).square().mean((1,2)).tolist()
            dest[name]=s
        ranked=rank(task,m.action_encoder,m.predict)
        assert ranked["groups"]==phy["groups"]
        dist=choose(ranked["cost"],np.asarray(phy["error"]))[0]
        ok=choose(ranked["cost"],np.asarray(phy["success"]))[0]
        zz,ctrl,_=held
        seq=zz[:,:1]
        control=m.action_encoder(ctrl)
        for j in range(5):
            seq=torch.cat((seq,m.predict(seq[:,-3:],control[:,max(0,j-2):j+1])[:,-1:]),1)
        return {"branches":dest,"distance":dist.tolist(),"success":ok.tolist(),"trajectory_mse":(seq[:,1:]-zz[:,1:]).square().mean((1,2)).tolist()}
    group=torch.arange(len(ids)*3).reshape(-1,3)
    out={"ids":{k:v[0] for k,v in sets.items()},"plans":phy["groups"],"held":held[2].tolist(),"native":score(),"splits":{}}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        tr,cal=group[order[:80]].flatten(),group[order[80:]].flatten()
        base=[z[:,:2].flatten(1),u.flatten(1)]
        signal=torch.cat([odd,odd+even],1)
        means=torch.empty_like(signal)
        for which in (*tr.reshape(4,-1),cal):
            fit=tr[~torch.isin(tr,which)]
            means[which]=predict_revision(base,signal,fit,which)
        odd_mean,full_mean=means.chunk(2,1)
        wrong=odd.clone()
        for ix in (tr,cal):
            wrong[ix]=odd[ix].roll(3,0)
        edits={"two":torch.zeros_like(odd),"odd":odd,"full":odd+even,"even":even,"wrong":wrong,
               "odd_centered":odd-odd_mean,"full_centered":odd+even-full_mean}
        # Identical design and calibration loss. Only the two-step training label changes.
        X=torch.cat([H[tr].flatten(0,1),F[tr]],0).double()
        s,V=torch.linalg.eigh(X@X.T)
        L=X.T@V
        check=F[cal]@L
        scale=X.square().sum(1).mean()
        entry={"train":ids[order[:80]].tolist(),"cal":ids[order[80:]].tolist(),"arms":{}}
        for mode,delta in edits.items():
            rhs=V.T@torch.cat([E[tr].flatten(0,1),residual[tr]-delta[tr]])
            best=None
            for reg in (.01,.1,1.,10.):
                coef=rhs/(s.clamp_min(0)[:,None]+reg*scale)
                move=check@coef
                alpha=((move*residual[cal]).sum()/move.square().sum().clamp_min(1e-16)).clamp(0,1)
                loss=float((alpha*move-residual[cal]).square().mean())
                if best is None or loss<best[0]:
                    best=loss,alpha*(L@coef)
            head.weight.copy_(init+best[1].T.float())
            r=score()
            r["label_power"]=(residual[cal]-delta[cal]).square().mean(-1).reshape(-1,3).mean(1).tolist()
            entry["arms"][mode]=r
        head.weight.copy_(init)
        entry["odd_predictability"]=float(1-(odd[cal]-odd_mean[cal]).square().mean()/odd[cal].square().mean())
        entry["even_energy_ratio"]=float(even[cal].square().mean()/odd[cal].square().mean())
        out["splits"][str(seed)]=entry
    (HERE/f"reflected-targets-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
