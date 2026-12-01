"""Audit pre-search scores against unseen complete searches and paired physical replays."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from equal_source_report import estimate, load

DEST=Path(__file__).resolve().parent/"plan-condition"/"reacher"
SEEDS=(328493,869761)


def interval(values):
    values=np.asarray(values)
    return dict(point=float(values[0]),ci=np.quantile(values[1:],[.025,.975]).tolist())


def weights(n):
    rng=np.random.default_rng(791329)
    return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),8000)))


def physical(arm):
    folder=DEST/arm
    scores=load(folder/"scores.json")
    digest=hashlib.sha256((folder/"scores.json").read_bytes()).hexdigest()
    assert digest==(folder/"frozen-sha256.txt").read_text()==(folder/"prediction-sha256.txt").read_text()
    for seed in SEEDS:
        assert (folder/"scores.json").stat().st_mtime_ns<(folder/f"seed-{seed}.json").stat().st_mtime_ns
    rows=load(folder/"replay.json")
    assert [(r["q"],r["episode"]) for r in rows]==[(r["q"],r["episode"]) for r in scores]
    return scores,rows


def velocity(rows,name,pack):
    placebo=load(DEST/"misassigned-actions.json")[name]
    w=weights(len(rows))/len(rows)
    e=[]
    for r,o in zip(rows,placebo,strict=True):
        assert (r["q"],r["episode"])==(o["q"],o["episode"])
        v=pack["qvel"][2*r["q"]]
        values=r["velocity"] if name=="pairs" else {k:r["v"+k] for k in ("both","prior")}
        e.append([np.linalg.norm(v-x) for x in (values["both"],values["prior"],o["v"])])
    own,prior,swapped=(w@e).T
    return dict(own=interval(own),prior=interval(prior),swapped=interval(swapped),
                prior_minus_own=interval(prior-own),swapped_minus_own=interval(swapped-own))


def discrimination(y,scores,w):
    results={}
    for key,v in scores.items():
        vals=np.asarray(v)
        delta=vals[:,None]-vals[None,:]
        pair=(delta>0)+.5*(delta==0)
        auc=[]
        for column in y.T:
            pos=w*column
            neg=w*(1-column)
            den=pos.sum(1)*neg.sum(1)
            num=((pos@pair)*neg).sum(1)
            auc.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))
        results[key]=np.mean(auc,axis=0)
    valid=np.isfinite(np.stack(list(results.values()))).all(0)
    assert valid[0]
    return {**{k:interval(v[valid]) for k,v in results.items()},
            **{"both_minus_"+k:interval((results["both"]-v)[valid]) for k,v in results.items() if k!="both"},
            "valid_bootstraps":int(valid.sum()-1)}


def natural(pack):
    scores,rows=physical("natural")
    y=np.array([[int(not s["first"]) for s in r["after"]] for r in rows])
    n=len(y); w=weights(n)
    pred={k:np.array([s[k] for s in scores]) for k in ("both","prior","distance")}
    brier={k:(v[:,None]-y)**2 for k,v in pred.items() if k!="distance"}
    order=np.argsort(pred["both"],kind="stable")
    low,high=np.array_split(order,2)
    freq=y.mean(1)
    valid=(w[:,high].sum(1)>0)&(w[:,low].sum(1)>0)
    diff=(w[valid][:,high]@freq[high])/w[valid][:,high].sum(1)-(w[valid][:,low]@freq[low])/w[valid][:,low].sum(1)
    return dict(n=n,failed=y.sum(0).tolist(),total=y.size,lower=[int(y[low].sum()),int(y[low].size)],
                higher=[int(y[high].sum()),int(y[high].size)],risk_difference=interval(diff),
                auc=discrimination(y,pred,w),velocity=velocity(scores,"natural",pack),
                brier={k:interval((w@v.mean(1))/n) for k,v in brier.items()},
                brier_gain=interval(w@(brier["prior"]-brier["both"]).mean(1)/n))


def report(pairs_only=False):
    for rel,sha in load(DEST.parent/"inputs.sha256.json").items():
        assert hashlib.sha256((DEST.parent/rel).read_bytes()).hexdigest()==sha
    pack=np.load(DEST/"test.npz")
    scores_a,data_a=physical("a"); scores_b,data_b=physical("b")
    observer=load(DEST/"observer.json")
    assert hashlib.sha256((DEST/"observer.json").read_bytes()).hexdigest()==(DEST/"observer.sha256").read_text()
    grad=load(DEST/"gradient.json")
    assert hashlib.sha256((DEST/"gradient.json").read_bytes()).hexdigest()==(DEST/"gradient.sha256").read_text()
    priv=load(DEST/"privileged.json")
    cover=load(DEST/"coverage.json")
    assert hashlib.sha256((DEST/"coverage.json").read_bytes()).hexdigest()==(DEST/"coverage.sha256").read_text()
    rows=[]; post={k:[] for k in ("both","prior","true")}
    names=("both","prior","own","gradient","always_a","sim_prior","sim_both","sim_true","robust","same_coverage")
    for a,b,ra,rb,g,p,o,c in zip(scores_a,scores_b,data_a,data_b,grad,priv,observer,cover,strict=True):
        assert all((r["q"],r["episode"])==(a["q"],a["episode"]) for r in (b,ra,rb,g,p,o,c))
        diff={k:b[k]-a[k] for k in ("both","prior","own")}
        diff.update(gradient=g["risk"][1]-g["risk"][0],always_a=1,robust=c["vote"],same_coverage=c["same_coverage"])
        for k in ("both","prior","true"):
            miss=np.mean(np.array(p[k])==0,axis=1)
            diff["sim_"+k]=miss[1]-miss[0]
        y=np.array([[int(not r["after"][i]["first"]) for r in (ra,rb)] for i in range(2)])
        for k in post:
            preference=np.sign([rb["post"][s][k]-ra["post"][s][k] for s in range(2)])
            post[k].append(preference*(y[:,1]-y[:,0])/2)
        rows.append(dict(task="reacher",episode=a["episode"],preference={k:float(np.sign(v)) for k,v in diff.items()},
                         failed=y,error=np.zeros_like(y)))
    v=estimate(rows,names,"both")
    for m in v["methods"].values():
        del m["error_reduction"]
    w=weights(len(rows))/len(rows)
    y=np.stack([r["failed"] for r in rows])
    def vote(method):
        return np.array([r["preference"][method] for r in rows])
    flips=vote("both")!=vote("prior")
    impact=(vote("both")-vote("prior"))[:,None]*(y[:,:,1]-y[:,:,0])/2
    changes=dict(changed=int(flips.sum()),unchanged_bootstraps=int((w[1:,flips].sum(1)==0).sum()),
                 rescued=float(np.maximum(impact,0).sum()),lost=float(np.maximum(-impact,0).sum()),
                 ceiling=float(np.abs(vote("both")-vote("prior")).mean()/2))
    rc=np.array([r["vote"] for r in cover])[:,None]
    same=np.array([r["same_coverage"] for r in cover])[:,None]
    gap=y[:,:,1]-y[:,:,0]
    active=rc[:,0]!=0
    decisive=gap[active]!=0
    coverage=dict(n=int(active.sum()),splits=int(decisive.sum()),
                  correct=int((gap[active]*rc[active]>0).sum()),
                  vs_same_coverage=interval(w@((rc-same)*gap/2).mean(1)))
    brier={k:(np.stack([[a[k],b[k]] for a,b in zip(scores_a,scores_b)])[:,None,:]-y)**2 for k in ("both","prior")}
    parts={}
    for k in brier:
        pred=np.array([[a[k],b[k]] for a,b in zip(scores_a,scores_b)])[:,None,:]
        residual=pred-y
        parts[k]=np.stack([residual.mean(2)**2,(np.diff(residual,axis=2)[:,:,0]/2)**2],axis=-1).mean(1)
        np.testing.assert_allclose(parts[k].sum(1),brier[k].mean((1,2)))
    gain=w@(parts["prior"]-parts["both"])
    pool={k:np.array([s[k] for pair in zip(scores_a,scores_b) for s in pair]) for k in ("both","prior","distance")}
    out=dict(paired=v,coverage=coverage,changes=changes,velocity=velocity(observer,"pairs",pack),
             auc=discrimination(y.transpose(0,2,1).reshape(-1,2),pool,np.repeat(w*len(rows),2,axis=1)),
             brier={k:interval(w@x.mean((1,2))) for k,x in brier.items()},
             brier_gain=interval(w@(brier["prior"]-brier["both"]).mean((1,2))),
             brier_decomposition={name:interval(values) for name,values in zip(("pair_mean","arm_difference"),gain.T)},
             post_gain={k:interval(w@np.mean(x,axis=1)) for k,x in post.items()},
             post_velocity_gain=interval(w@(np.mean(post["both"],axis=1)-np.mean(post["prior"],axis=1))),
             screened=len(pack["eps"]),initial_successes=sum(r["logged"] for r in load(DEST/"initial.json")))
    if pairs_only:
        print(json.dumps(out,allow_nan=False))
        return
    out["natural"]=natural(pack)
    (DEST.parent/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(dict(n=v["n"],splits=v["discordant"],methods={k:[m["gain"]["point"],m["correct"]] for k,m in v["methods"].items()},
                          natural=out["natural"],velocity=out["velocity"]),allow_nan=False))


if __name__=="__main__":
    report("--pairs" in sys.argv[1:])
