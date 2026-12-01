"""Score physical- and model-based susceptibility on complete same-goal queries."""
import json

import numpy as np

from paired_training import FAMILIES,OUT,SPLITS,TASKS,read,weights

METRICS=("physical","physical_centered","decoded","decoded_centered","initial_error")


def summarize(rows,w):
    y=np.array([np.mean(r["fail"],axis=0) for r in rows])
    d=y[:,1]-y[:,0]
    w=w/w.sum(axis=1,keepdims=True)
    def point(v):
        z=w@v
        return dict(value=float(z[0]),ci=np.quantile(z[1:],[.025,.975]).tolist())
    result=dict(n=len(y),random=float(1-y.mean()),always_a=float(1-y[:,0].mean()),
                always_b=float(1-y[:,1].mean()))
    values={}
    for k in METRICS:
        difference=np.array([r["arm_b"][k]-r["arm_a"][k] for r in rows])
        if k=="initial_error":
            # Treat numerically identical replayed endpoints as tied.
            difference[np.abs(difference)<1e-8]=0
        side=np.sign(difference)
        value=side*d/2
        prob_gain=difference*d/2-difference**2/4
        seed_wins=ties=discord=0
        for sign,r in zip(side,rows,strict=True):
            for a,b in r["fail"]:
                if a!=b:
                    discord+=1
                    seed_wins+=int(sign*(b-a)>0)
                    ties+=int(sign==0)
        z=dict(success=float(1-y.mean()+value.mean()),gain=point(value),
               vs_a=point(value-d/2),vs_b=point(value+d/2),ties=int(np.sum(side==0)),
               correct=seed_wins,discordant=discord,ties_on_disagreement=ties)
        if k!="initial_error":
            z["brier_gain"]=point(prob_gain)
        result[k]=z
        values[k]=value
    result["physics_vs_decoded"]=point(values["physical"]-values["decoded"])
    result["physics_vs_margin"]=point(values["physical"]-values["initial_error"])
    return result


def main():
    rows=sum((read(OUT/f"fragility-{t}.json") for t in TASKS),[])
    source=read(OUT/"inputs.json")
    identity=lambda r:(r["task"],r["split"],r["episode"],r["q"])
    assert [identity(r) for r in source]==[identity(r) for r in rows]
    assert all(a["fail"]==b["fail"] for a,b in zip(source,rows,strict=True))
    w=weights(rows,10000)
    result={"all":summarize(rows,w)}
    for field,labels in [("family",FAMILIES),("split",SPLITS),("task",TASKS)]:
        result[field]={}
        for label in labels:
            mask=np.array([r[field]==label for r in rows])
            result[field][label]=summarize([r for r,v in zip(rows,mask) if v],w[:,mask])
    (OUT/"fragility-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result["all"],indent=2))


if __name__=="__main__":
    main()
