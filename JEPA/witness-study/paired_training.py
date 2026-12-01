"""Fit the same one-dimensional risk model to marginal or within-query outcomes."""
import json
from pathlib import Path

import numpy as np
import torch

from loss import forecast
from task_units import error_units, load, model_for, readout

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"paired-training"
TASKS = ("tworooms","reacher","pusht","cube")
SPLITS = ("timing","replication","factual-support","probability")
FAMILIES = ("wait","reverse","transfer")


def read(path):
    return json.loads(path.read_bytes())


def physical(folder,split):
    if split in ("timing","replication"):
        file = "placement-results.json" if split=="timing" else "placement-unshifted-results.json"
        return {r["q"]:[[1-int(r[k+"_success"]) for k in ("early","late")]] for r in read(folder/file)
                if r["eligible"] and r["early_logged"] and r["late_logged"]}
    result = {}
    if split=="factual-support":
        files = ("pair-results.json","pair-seed-181964.json","pair-seed-742191.json")
        for file in files:
            for r in read(folder/file):
                a,b=r["original"],r["reversed"]
                assert a["q"]==b["q"] and a["episode"]==b["episode"]
                result.setdefault(a["q"],[]).append([1-int(a["success"]),1-int(b["success"])])
    else:
        for file in ("physical-713413.json","physical-824953.json"):
            table=read(folder/file)
            left={r["q"]:r for r in table["original"]}
            for b in table["alternative"]:
                a=left[b["q"]]
                assert a["episode"]==b["episode"]
                result.setdefault(b["q"],[]).append([int(a["failed"]),int(b["failed"])])
    return result


@torch.inference_mode()
def extract():
    torch.set_num_threads(1)
    rows=[]
    for task in TASKS:
        ref=ROOT/"prospective"/task
        source=load(ref)
        model=model_for(task,source["actions"].shape[-1])
        decode=readout(task,[ref])
        for split,family in zip(SPLITS,("wait","wait","reverse","transfer"),strict=True):
            folder=ROOT/split/task
            names={"wait":("placement-early","placement-late"),"reverse":("original","reversed"),
                   "transfer":("original","alternative")}[family]
            outcomes=physical(folder,split)
            qs=sorted(outcomes)
            arms=[]
            for name in names:
                p=folder/name
                d=load(p)
                lookup={r["q"]:i for i,r in enumerate(read(p/"scores.json"))}
                idx=[lookup[q] for q in qs]
                eps=d["eps"][idx]
                new=set(eps//101 if task=="pusht" else eps)
                old=set(source["eps"]//101 if task=="pusht" else source["eps"])
                assert new.isdisjoint(old)
                a=d["actions"][idx]
                u=torch.tensor((a-source["mean"])/source["sd"],dtype=torch.float32).reshape(len(a),5,-1)
                h=d["start"][idx].reshape(len(a),1,-1)
                g=d["goal"][idx].reshape(len(a),-1)
                z=forecast(model,torch.from_numpy(h),u).numpy()
                feature=np.log1p(error_units(task,decode(z),decode(g),local=True))
                arms.append((eps,h,g,feature))
            for i in range(3):
                np.testing.assert_array_equal(arms[0][i],arms[1][i])
            for j,q in enumerate(qs):
                ep=int(arms[0][0][j])
                rows.append(dict(task=task,split=split,family=family,q=q,episode=ep,
                                 group=ep//101 if task=="pusht" else ep,
                                 x=[arm[3][j] for arm in arms],fail=outcomes[q]))
    return rows


def weights(rows,nboot):
    rng=np.random.default_rng(286099)
    w=np.ones((nboot+1,len(rows)))
    for split in SPLITS:
        for task in TASKS:
            ix=np.array([i for i,r in enumerate(rows) if r["split"]==split and r["task"]==task])
            group,code=np.unique([rows[i]["group"] for i in ix],return_inverse=True)
            draws=rng.multinomial(len(group),np.full(len(group),1/len(group)),size=nboot)
            w[1:,ix]=draws[:,code]
    return w


def run(rows,nboot=8000):
    w=weights(rows,nboot)
    tasks=np.array([r["task"] for r in rows])
    family=np.array([r["family"] for r in rows])
    y=np.array([np.mean(r["fail"],axis=0) for r in rows])
    x=np.array([r["x"] for r in rows])
    dx=x[:,1]-x[:,0]
    dy=y[:,1]-y[:,0]
    xm,ym=x.mean(1),y.mean(1)
    pred=np.zeros((2,len(w),len(rows)))
    effects={}
    for fam in FAMILIES:
        hold=family==fam
        numerator=np.zeros((2,len(w)))
        denominator=np.ones((2,len(w)))  # unit ridge penalty
        scales={}
        parts={}
        for task in TASKS:
            subset=tasks==task
            excluded={r["group"] for r,keep in zip(rows,hold & subset) if keep}
            fit=np.array([s and not h and r["group"] not in excluded
                          for r,s,h in zip(rows,subset,hold,strict=True)])
            ww=w[:,fit]
            n=ww.sum(1)
            assert np.all(n>0)
            mx=(ww@xm[fit])/n
            my=(ww@ym[fit])/n
            between_x=np.maximum(ww@(xm[fit]**2)-n*mx**2,0)
            within_x=ww@(dx[fit]**2/4)
            scale=np.sqrt((between_x+within_x)/n).clip(1e-8)
            between=ww@(xm[fit]*ym[fit])-n*mx*my
            within=ww@(dx[fit]*dy[fit]/4)
            numerator[0]+=(between+within)/scale
            numerator[1]+=within/scale
            denominator[0]+=(between_x+within_x)/scale**2
            denominator[1]+=within_x/scale**2
            scales[task]=scale
            parts[task]=dict(n=int(n[0]),between=float(between[0]/n[0]),within=float(within[0]/n[0]))
        beta=numerator/denominator
        for task in TASKS:
            targets=np.flatnonzero(hold & (tasks==task))
            pred[:,:,targets]=np.clip((beta/scales[task])[:,:,None]*dx[targets],-1,1)
        effects[fam]=dict(marginal_slope=beta[0,0],paired_slope=beta[1,0],covariance=parts)
    def summarize(who):
        sw=w[:,who]
        mass=sw.sum(1)
        valid=mass>0
        sw=sw[valid]/mass[valid,None]
        h=pred[:,valid][:,:,who]/2
        d=dy[who]
        gain=(sw*(h*d-h*h)).sum(-1)
        value=(sw*np.sign(h)*d/2).sum(-1)
        outs={}
        def report(name,v):
            outs[name]=dict(estimate=float(v[0]),ci=np.quantile(v[1:],[.025,.975]).tolist())
        for k,name in enumerate(("marginal","paired")):
            report(name+"_brier_gain",gain[k])
            report(name+"_success_gain",value[k])
        report("paired_minus_marginal_brier",gain[1]-gain[0])
        report("paired_minus_marginal_success",value[1]-value[0])
        ya,yb=y[who].T
        outs.update(n=int(who.sum()),always_a=float(1-ya.mean()),always_b=float(1-yb.mean()),
                    paired_success=float(1-(ya+yb).mean()/2+value[1,0]))
        return outs
    output=dict(by_family={f:summarize(family==f) for f in FAMILIES},
                by_task={t:summarize(tasks==t) for t in TASKS},
                all=summarize(np.ones(len(rows),bool)),fits=effects)
    return output


if __name__=="__main__":
    rows=extract()
    results=run(rows)
    (OUT/"inputs.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    (OUT/"transfer.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results["all"],indent=2))
