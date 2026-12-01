"""Use the third logged outcome to choose a finite update among exactly equal two-step fits."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from equal_log_update import change, evaluation, factual, regularized
from witness_switch import pair_metrics
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets


def third(model,z,u,mid,end):
    h=torch.stack((z[:,1],mid,end),1)
    a=model.action_encoder(u[:,1:4])
    return collect(model,h,a)


def full_gradient(model,z,u,terminal_only=False):
    head=model.pred_proj.net[-1]
    head.weight.requires_grad_(True)
    with torch.enable_grad():
        _,_,mid,end,_=factual(model,z,u)
        f=third(model,z,u,mid,end)
        prediction=head(f.float())
        loss=(prediction-z[:,4]).square().mean()
        if not terminal_only:
            loss=loss+(mid-z[:,2]).square().mean()+(end-z[:,3]).square().mean()
        gradient,=torch.autograd.grad(loss,head.weight)
    head.weight.requires_grad_(False)
    return -gradient.T.double()


def errors(model,z,u):
    _,_,mid,end,_=factual(model,z,u)
    far=model.pred_proj.net[-1](third(model,z,u,mid,end).float())
    return torch.stack([(v-z[:,j]).square().mean(1) for v,j in ((mid,2),(end,3),(far,4))],1)


def follow_score(m,test,follow):
    ids,h,prev,actions,_,_=test
    last,y,dist=follow
    n,k=actions.shape[:2]
    mid=m.predict(h[:,:2],m.action_encoder(prev))[:,-1]
    stack=lambda *vs:torch.stack(vs,1)
    first=stack(h[:,0],h[:,1],mid).repeat_interleave(k,0)
    a=torch.cat((prev.repeat_interleave(k,0),actions.flatten(0,1)[:,None]),1)
    end=m.predict(first,m.action_encoder(a))[:,-1]
    second=torch.cat((first[:,1:],end[:,None]),1)
    b=torch.cat((a[:,1:],last.repeat_interleave(k,0)),1)
    far=m.predict(second,m.action_encoder(b))[:,-1].reshape(n,k,-1).double()
    err=far-y
    cost=(far[:,:,None]-y[:,None]).square().mean(-1).numpy()
    return {"scores":pair_metrics(cost,dist),"mse":err.square().mean((1,2)).numpy(),
            "contrast":(err-err.mean(1,keepdim=True)).square().mean((1,2)).numpy()}


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/name/task/"observations.npz") for name in ("timing","prospective","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    orig=head.weight.clone()
    f,g,p,y,_=factual(m,z,u)
    tests=test_sets(task,set(ids))
    records={name:{} for name in tests}
    records["third_natural"]={}
    follow_file="aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{follow_file}-{task}.npz") as data:
        np.testing.assert_array_equal(data["ids"],tests["natural"][0])
        follow=(torch.from_numpy(data["action"]),torch.from_numpy(data["end"]).double(),data["dist"])
    logs={}
    pack={"test":{k:v[0] for k,v in tests.items()},"seeds":{}}
    for seed in SEEDS:
        perm=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,cal,held=perm[:64],perm[64:88],perm[88:]
        X=torch.cat((f[fit],g[fit]))
        Y=torch.cat((z[fit,2]-p[fit],z[fit,3]-y[fit])).double()
        base=regularized(X,Y)
        base*=min(1.,float(.02*orig.norm()/base.norm()))
        head.weight.copy_(orig+base.T.float())
        f1,g1,mid,end,_=factual(m,z[fit],u[fit])
        Q,S,_=torch.linalg.svd(torch.cat((f1,g1)).T,full_matrices=False)
        Q=Q[:,S>S[0]*1e-10]
        features=third(m,z[fit],u[fit],mid,end)
        residual=(z[fit,4]-head(features.float())).double()
        A=features-(features@Q)@Q.T
        constrained=regularized(A,residual)
        budget=min(float(.02*orig.norm()),float(constrained.norm()))
        def match(d):
            return d*(budget/d.norm().clamp_min(1e-18))
        # Third frame predicts along a single factual action sequence in all supervision arms.
        candidates={"two":torch.zeros_like(base),"constrained":match(constrained),
                    "wrong":match(regularized(A,residual.roll(1,0))),
                    "last_only":match(regularized(features,residual)),
                    "three_gradient":match(full_gradient(m,z[fit],u[fit]))}
        # With Euclidean steepest descent, this fraction is both the relative update energy
        # and the retained first-order loss reduction after projecting the gradient.
        ordinary=candidates["three_gradient"]
        final_gradient=full_gradient(m,z[fit],u[fit],terminal_only=True)
        def silent_fraction(d):
            return float((d-Q@(Q.T@d)).square().sum()/d.square().sum())
        attribution={"three_losses":silent_fraction(ordinary),"terminal_only":silent_fraction(final_gradient),
                     "isotropic_reference":1-Q.shape[1]/len(Q)}
        # Give every direction its own step, selected before branch outcomes are read.
        scale0=errors(m,z[cal],u[cal]).mean(0).clamp_min(1e-12)
        scales={}
        for mode,d in list(candidates.items()):
            if mode=="two":
                continue
            choices=[]
            for s in (0.,1/128,1/32,1/8,1/4,1/2,1.):
                head.weight.copy_(orig+(base+s*d).T.float())
                choices.append((float((errors(m,z[cal],u[cal]).mean(0)/scale0).mean()),s))
            scales[mode]=min(choices)[1]
            candidates["cal_"+mode]=scales[mode]*d
        meta={"fit":ids[fit].tolist(),"cal":ids[cal].tolist(),"held":ids[held].tolist(),"scales":scales,
              "gradient_attribution":attribution,"arms":{}}
        for mode,d in candidates.items():
            head.weight.copy_(orig+(base+d).T.float())
            _,_,m2,e2,_=factual(m,z[fit],u[fit])
            e3=head(third(m,z[fit],u[fit],m2,e2).float())
            maxdiff=float(max((m2-mid).abs().max(),(e2-end).abs().max()))
            if mode.removeprefix("cal_") in ("constrained","wrong","two"):
                assert maxdiff<2e-4
                torch.testing.assert_close(e3.double()-z[fit,4],features@d-residual,rtol=1e-4,atol=8e-5)
            _,_,h2,h3,_=factual(m,z[held],u[held])
            h4=head(third(m,z[held],u[held],h2,h3).float())
            mse=[(out-z[held,i]).square().mean(1).tolist() for i,out in ((2,h2),(3,h3),(4,h4))]
            meta["arms"][mode]={"two_max_diff":maxdiff,"fit_third_mse":float((e3-z[fit,4]).square().mean()),
                                "held_horizons":np.mean(mse,axis=1).tolist(),"update_norm":float(d.norm())}
            logs.setdefault(mode,{})
            for j,ep in enumerate(ids[held].tolist()):
                logs[mode].setdefault(ep,[]).append(mse[2][j])
            for name,test in tests.items():
                r=evaluation(m,test)
                r.pop("p")
                records[name].setdefault(mode,[]).append(r)
            records["third_natural"].setdefault(mode,[]).append(follow_score(m,tests["natural"],follow))
        head.weight.copy_(orig)
        pack["seeds"][str(seed)]=meta
    pack["panels"]={}
    for tag,series in records.items():
        ranks={k:[r["scores"] for r in rs] for k,rs in series.items()}
        pack["panels"][tag]={}
        for arm in ("constrained","cal_constrained"):
            pack["panels"][tag][arm]={k:{"physical":summarize(ranks,k)[arm],
                    "contrast_reduction":change(series,"contrast",arm,k),
                    "mse_reduction":change(series,"mse",arm,k)} for k in ranks if k!=arm}
    common=sorted(logs["two"])
    series={k:[{"mse":np.array([np.mean(v[i]) for i in common])}] for k,v in logs.items()}
    pack["held_third_reduction"]={arm:{k:change(series,"mse",arm,k) for k in series if k!=arm}
                                 for arm in ("constrained","cal_constrained")}
    (HERE/f"third-frame-constraint-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,pack["held_third_reduction"]["cal_constrained"]["cal_three_gradient"],
          pack["panels"]["third_natural"]["cal_constrained"]["cal_three_gradient"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
