"""A single observed terminal certifies a weak optimum for each scalar goal it attained."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from action_moment import collect
from log_displacement import views,test
from method_pilot import HERE,SEEDS
from trace_offset import assemble


def coordinates(pred,ends,unit):
    # The scalar residuals for the alternatives stay fixed during this update.
    distance=(pred-ends[:,None])@unit.T
    return distance[:,0],distance[:,1:].abs().amin(1)


def term(err,bound,mode):
    if mode=="raw":
        return err.square().mean()
    if mode=="wrong":
        bound=bound.roll(1,1)
    miss=(err.abs()-bound).clamp_min(0)
    if mode=="size":
        with torch.no_grad():
            w=(err.abs()*miss).sum(1)/err.square().sum(1).clamp_min(1e-20)
        return (w*err.square().mean(1)).mean()
    return miss.square().mean()


@torch.no_grad()
def evaluate_logs(task):
    m,x,u,ids,H,E,_,_=assemble(task)
    sets,plan=views(task,ids)
    head=m.pred_proj.net[-1]
    initial=head.weight.clone()
    result={"ids":{tag:p[0] for tag,p in sets.items()},"plans":plan[3],"seeds":{}}
    result["native"]=test(m,m.predict,sets,plan)
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(ids),generator=rng)
        tr=groups[perm[:80]].flatten()
        support,query=tr.reshape(2,-1)
        row={"fit":ids[perm[:80]].tolist(),"held":ids[perm[80:]].tolist(),"arms":{}}
        banks=[]
        for source in (query,support):
            displacement=x[source,3]-x[source,1]
            select=torch.randperm(len(source),generator=rng)[:64]
            unit=F.normalize(displacement[select],dim=1)
            banks.append(unit)
        ac=m.action_encoder(u[tr])
        mid=m.predict(x[tr,:2],ac[:,:2])[:,-1:]
        context=torch.cat((x[tr,:2],mid),1)
        feat=collect(m,context,ac).float()
        p=head(feat)
        pred=[p]
        for offset in (1,3,7,13,21):
            alt=u[tr,2].reshape(80,3,-1).roll(offset,0).reshape(len(tr),-1)
            cmd=torch.cat((u[tr,:2],alt[:,None]),1)
            pred.append(head(collect(m,context,m.action_encoder(cmd)).float()))
        menus=torch.stack(pred,1)
        ends=x[tr,3]
        true_mse=(p-ends).square().mean()
        normal=F.normalize(torch.randn(64,p.shape[1],generator=rng),dim=1)
        fixed={}
        for label,basis in (("motion",banks),("random",[normal,normal])):
            err,bound=zip(*[coordinates(q,y,v) for q,y,v in zip(menus.chunk(2),ends.chunk(2),basis)])
            err,bound=torch.cat(err),torch.cat(bound)
            scale=float(true_mse/err.square().mean().clamp_min(1e-20))
            fixed[label]=(torch.stack(basis),err,bound,scale)
            whole=(menus-ends[:,None]).square().mean(2)
            whole_ok=whole[:,0]<=whole[:,1:].amin(1)
            violated=(err.abs()>bound)
            row[label]={"full_wins":int(whole_ok.sum()),"windows":len(tr),
                        "part_fails":float(violated.float().mean()),"part_fails_given_win":float(violated[whole_ok].float().mean()),
                        "n_win_with_violation":int((violated.any(1)&whole_ok).sum()),"scale":scale}
        batches=[torch.randperm(len(tr),generator=rng)[:32] for _ in range(72)]
        H0=H[tr].float()
        E0=E[tr].float()
        for mode in ("ordinary","raw","cell","size","wrong","random","double"):
            basis,err,bound,scale=fixed["random" if mode=="random" else "motion"]
            delta=torch.zeros_like(initial,requires_grad=True)
            opt=torch.optim.AdamW([delta],lr=1e-4,weight_decay=.001)
            with torch.enable_grad():
                for ix in batches:
                    move=feat[ix]@delta.T
                    ordinary=(p[ix]+move-ends[ix]).square().mean()
                    loss=(H0[ix]@delta.T-E0[ix]).square().mean()+ordinary
                    if mode=="double":
                        loss=loss+ordinary
                    elif mode!="ordinary":
                        v=basis[(ix>=len(tr)//2).long()]
                        e=err[ix]+(v@move[:,:,None]).squeeze(-1)
                        loss=loss+scale*term(e,bound[ix],mode)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            head.weight.copy_(initial+delta.detach())
            row["arms"][mode]=test(m,m.predict,sets,plan)
            head.weight.copy_(initial)
        result["seeds"][str(seed)]=row
        (HERE/f"partial-goal-{task}.json").write_text(json.dumps(result,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for t in sys.argv[1:]:
        evaluate_logs(t)
