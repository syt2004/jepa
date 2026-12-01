"""Separate pre-search prediction of the edit from prediction of its consequences."""
from itertools import combinations
import json

import numpy as np

from cem_direction import actual_edits,names_for
from paired_training import FAMILIES,OUT,ROOT,SPLITS,TASKS,read,weights
from task_units import load


def collect():
    original=read(OUT/"inputs.json")
    by_id={(r["task"],r["split"],r["q"]):r for r in original}
    rows=[]
    for task in TASKS:
        forecast=read(OUT/f"direction-{task}.json")
        physics=read(OUT/f"edit-replay-{task}.json")
        records={(r["split"],r["arm"],r["q"]):r for r in physics}
        for split in SPLITS:
            folder=ROOT/split/task
            views=[load(folder/p) for p in names_for(split)]
            src=load(ROOT/"prospective"/task)
            local={(r["arm"],r["q"]):r for r in forecast if r["split"]==split}
            for q in sorted(q for s,q in local if s==0):
                row=by_id[task,split,q]
                edits,real=[],[]
                predictions=[]
                for arm,name in enumerate(names_for(split)):
                    r=local[arm,q]
                    check=records[split,arm,q]
                    j=r["j"]
                    assert r["episode"]==check["episode"]==views[arm]["eps"][j]==row["episode"]
                    actual=actual_edits(folder,split,name,q,j,views[arm]["actions"][j],src["sd"])
                    pred=np.array(r["edit"])
                    np.testing.assert_allclose(((actual-pred)**2).mean((1,2)),check["squared_error"])
                    edits.append(pred.ravel())
                    real.append(actual.reshape(len(actual),-1))
                    predictions.append([*check["model"],*check["physical"]])
                target=np.stack(real)
                estimate=np.stack(edits)[:,None,:]
                y=np.mean(row["fail"],axis=0)
                delta=y[1]-y[0]
                score=np.diff(np.array(predictions),axis=0)[0]
                value=np.sign(score)*delta/2
                actual_energy=float(np.mean(target**2))
                err=float(np.mean((target-estimate)**2))
                c=(target[0]+target[1])/2
                d=(target[1]-target[0])/2
                c_hat=estimate.mean(0)
                d_hat=(estimate[1]-estimate[0])/2
                ce=float(np.mean(c**2)); de=float(np.mean(d**2))
                cerr=float(np.mean((c-c_hat)**2)); derr=float(np.mean((d-d_hat)**2))
                np.testing.assert_allclose([ce+de,cerr+derr],[actual_energy,err])
                dots=(target*estimate).mean(axis=-1)
                cosine=float(np.mean(dots/np.maximum(np.sqrt((target**2).mean(-1)*(estimate**2).mean(-1)),1e-12)))
                component=lambda x: float(np.mean([np.mean(x[i]*x[j]) for i,j in combinations(range(len(x)),2)]))
                repeat=len(c)>1
                rows.append(dict(**row,value=value,ce=ce,de=de,cerr=cerr,derr=derr,cosine=cosine,
                                 repeat=repeat,c_signal=component(c) if repeat else 0.,d_signal=component(d) if repeat else 0.))
    return rows


def summarize(rows,w):
    w=w/w.sum(axis=1,keepdims=True)
    def report(v):
        return dict(point=float(v[0]),ci=np.quantile(v[1:],[.025,.975]).tolist())
    col=lambda key:np.array([r[key] for r in rows])
    total=lambda key:w@col(key)
    ce,de=total("ce"),total("de")
    cerr,derr=total("cerr"),total("derr")
    out=dict(n=len(rows),cosine=report(total("cosine")),r2=report(1-(cerr+derr)/(ce+de)),
             common_r2=report(1-cerr/ce),specific_r2=report(1-derr/de))
    vals=w@np.stack([r["value"] for r in rows])
    for j,k in enumerate(("model_forward","model_reverse","physics_forward","physics_reverse")):
        out[k]=report(vals[:,j])
    out["physics_direction_benefit"]=report(vals[:,2]-vals[:,3])
    eligible=col("repeat")
    if np.any(eligible):
        denom_c=w@(col("ce")*eligible); denom_d=w@(col("de")*eligible)
        assert np.all(denom_c>0) and np.all(denom_d>0)
        cs,ds=total("c_signal"),total("d_signal")
        out["repeat_n"]=int(eligible.sum())
        out["repeat_r2_ceiling"]=report((cs+ds)/(denom_c+denom_d))
        out["repeat_r2_realized"]=report(1-(w@((col("cerr")+col("derr"))*eligible))/(denom_c+denom_d))
        out["repeat_common_ceiling"]=report(cs/denom_c)
        out["repeat_specific_ceiling"]=report(ds/denom_d)
        out["repeat_specific_r2"]=report(1-(w@(col("derr")*eligible))/denom_d)
    return out


def main():
    rows=collect()
    w=weights(rows,10000)
    result={"all":summarize(rows,w)}
    for key,labels in [("family",FAMILIES),("task",TASKS)]:
        result[key]={}
        for label in labels:
            selected=np.array([r[key]==label for r in rows])
            result[key][label]=summarize([r for r,k in zip(rows,selected) if k],w[:,selected])
    (OUT/"direction-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result["all"],indent=2))


if __name__=="__main__":
    main()
