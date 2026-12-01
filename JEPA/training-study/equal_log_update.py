"""Choose between finite head updates with identical factual two-step predictions."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from balanced_response import alternative
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def factual(model,z,u):
    ac=model.action_encoder(u[:,:3])
    f=collect(model,z[:,:2],ac[:,:2])
    mid=model.pred_proj.net[-1](f.float())
    h=torch.cat((z[:,:2],mid[:,None]),1)
    g=collect(model,h,ac)
    end=model.pred_proj.net[-1](g.float())
    return f,g,mid,end,h


def regularized(X,Y):
    gram=X@X.T
    penalty=.1*gram.diag().mean().clamp_min(1e-16)
    return X.T@torch.linalg.solve(gram+penalty*torch.eye(len(X),dtype=X.dtype),Y)


def orthogonal_adjustment(C,Q,base):
    # Q spans the logged feature rows. Its orthogonal complement preserves them exactly.
    Z=C-(C@Q)@Q.T
    return regularized(Z,-C@base)


def evaluation(model,test):
    ids,h,prev,commands,y,physical=test
    head=model.pred_proj.net[-1]
    mid=model.predict(h[:,:2],model.action_encoder(prev))[:,-1:]
    feat=alternative(model,torch.cat((h[:,:2],mid),1),prev,commands)
    out=head(feat.float()).double()
    error=out-y
    dist=(out[:,:,None]-y[:,None].double()).square().mean(-1)
    stats=pair_metrics(dist.numpy(),physical)
    return {"scores":stats,"mse":error.square().mean((1,2)).numpy(),
            "contrast":(error-error.mean(1,keepdim=True)).square().mean((1,2)).numpy(),"p":out}


def change(rows,key,mode,ref):
    av=lambda arm:np.mean([r[key] for r in rows[arm]],axis=0)
    a,b=av(mode),av(ref)
    w=np.random.default_rng(4519).multinomial(len(a),np.full(len(a),1/len(a)),4000)
    ci=np.quantile(100*(w@(b-a))/(w@b),[.025,.975])
    return [float(v) for v in (100*(b-a).sum()/b.sum(),*ci)]


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/name/task/"observations.npz") for name in ("timing","prospective","replication")]
    z,raw=(torch.cat([a[i] for a in parts]) for i in (0,1))
    ids=np.concatenate([a[2] for a in parts])
    tests=test_sets(task,set(ids))
    m=model_for(task,raw.shape[-1]//5).requires_grad_(False).eval()
    head=m.pred_proj.net[-1]
    orig=head.weight.clone()
    f,g,p,y,_=factual(m,z,raw)
    rows={tag:{} for tag in tests}
    out={"tests":{k:v[0] for k,v in tests.items()},"seeds":{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(z),generator=gen)
        fit,hold=perm[:64],perm[64:]
        X=torch.cat((f[fit],g[fit]))
        Y=torch.cat((z[fit,2]-p[fit],z[fit,3]-y[fit])).double()
        base=regularized(X,Y)
        # A small finite step keeps the absolute model change comparable across tasks.
        base=base*min(1.,float(.02*orig.norm()/base.norm()))
        head.weight.copy_(orig+base.T.float())
        f1,g1,pm,pe,h=factual(m,z[fit],raw[fit])
        keep=torch.cat((f1,g1))
        Q,S,_=torch.linalg.svd(keep.T,full_matrices=False)
        Q=Q[:,S>S[0]*1e-10]
        us=raw[fit]
        # Six donor actions from the same training split, reused across all protection controls.
        offsets=(torch.randperm(len(fit)-1,generator=gen)[:6]+1).tolist()
        cmds=torch.stack([us[:,2].roll(v,0) for v in offsets],1)
        feats=alternative(m,h,us[:,:2],cmds)
        C=feats-feats.mean(1,keepdim=True)
        # Break only the grouping into a common history, keeping the features themselves.
        mixed=torch.stack([feats[:,j].roll(j,0) for j in range(feats.shape[1])],1)
        mixed=mixed-mixed.mean(1,keepdim=True)
        C=C.flatten(0,1)
        guard=orthogonal_adjustment(C,Q,base)
        wrong=orthogonal_adjustment(mixed.flatten(0,1),Q,base)
        wrong=wrong*(guard.norm()/wrong.norm().clamp_min(1e-14))
        info={"fit":ids[fit].tolist(),"validation":ids[hold].tolist(),"rank":Q.shape[1],"arms":{}}
        held_ref=None
        for arm,delta in (("ordinary",base),("guard",base+guard),("opposite",base-guard),
                          ("wrong_groups",base+wrong),("deployed",torch.zeros_like(base))):
            head.weight.copy_(orig+delta.T.float())
            _,_,mid,end,_=factual(m,z[fit],us)
            drift=float(max((mid-pm).abs().max(),(end-pe).abs().max()))
            if arm!="deployed":
                assert drift<2e-4,(arm,drift)
                torch.testing.assert_close(keep@(delta-base),torch.zeros_like(keep@base),rtol=0,atol=1e-7)
            _,_,vh,ve,_=factual(m,z[hold],raw[hold])
            held=torch.stack(((vh-z[hold,2]).square().mean(1),(ve-z[hold,3]).square().mean(1)),1).double()
            if arm=="ordinary":
                held_ref=held
            info["arms"][arm]={"factual_max_diff":drift,"norm_ratio":float(delta.norm()/base.norm()),
                               "protected_change_ratio":float((C@delta).square().sum()/(C@base).square().sum()),
                               "held_log_mse_ratio":float(held.sum()/held_ref.sum())}
            for name,test in tests.items():
                result=evaluation(m,test)
                result.pop("p")
                rows[name].setdefault(arm,[]).append(result)
        out["seeds"][str(seed)]=info
        head.weight.copy_(orig)
    out["panels"]={}
    for tag,series in rows.items():
        rank={k:[r["scores"] for r in rs] for k,rs in series.items()}
        out["panels"][tag]={ref:{"physical":summarize(rank,ref)["guard"],
                                 "mse_reduction":change(series,"mse","guard",ref),
                                 "contrast_reduction":change(series,"contrast","guard",ref)} for ref in rank if ref!="guard"}
        out["panels"][tag]["ordinary_vs_deployed"]={"physical":summarize(rank,"deployed")["ordinary"],
            "mse_reduction":change(series,"mse","ordinary","deployed"),
            "contrast_reduction":change(series,"contrast","ordinary","deployed")}
    (HERE/f"equal-log-update-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["panels"]["natural"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
