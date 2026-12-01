"""Held-out selection, a matched causal contrast, and a seed-coupling control."""
import hashlib
import json
from pathlib import Path

import numpy as np

from equal_source_report import TASKS, estimate, load

ROOT=Path(__file__).resolve().parent
DEST=ROOT/"gradient-conflict"
METHODS=("conflict","early","terminal","always_a")


def analyse(batch):
    primary=batch=="support-holdout"
    rows=[]
    moves=[]
    model=[]
    by_task={}
    for task in TASKS:
        dest=DEST/task
        paths=[dest/f"{b}.json" for b in ("support-holdout","equal-source","mean-edit")]+[dest/"moves.npy"]
        assert hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()==(dest/"sha256.txt").read_text()
        path=dest/"replay.json" if primary else ROOT/"first-hit"/task/f"paths-{batch}.json"
        if primary:
            assert max(p.stat().st_mtime_ns for p in paths)<path.stat().st_mtime_ns
        records=load(path)
        ids=[r["episode"]//101 if task=="pusht" else r["episode"] for r in records]
        assert len(set(ids))==len(records)
        start=len(rows)
        for p,r in zip(load(dest/f"{batch}.json"),records,strict=True):
            assert (r["q"],r["episode"])==(p["q"],p["episode"])
            first=r["after"] if primary else [[x["first"] for x in s] for s in r["after"]]
            y=(np.array(first)==0).astype(int)
            preference={k:float(np.sign(p[k][1]-p[k][0])) for k in METHODS[:3]}
            preference["always_a"]=1.
            rows.append(dict(task=task,episode=r["episode"],failed=y,error=np.zeros_like(y),preference=preference))
            if primary:
                moves.append(np.asarray(r["altered"])>0)
                model.append([[p["protect_early"],p["erase_early"]],[p["protect_end"],p["erase_end"]],
                              [p["early"],p["terminal"]]])
        subset=rows[start:]
        out=estimate(subset,METHODS,"conflict")
        by_task[task]={"n":len(subset),"failures":out["failed"],"split":sum(out["discordant"]),
                       "correct":sum(out["methods"]["conflict"]["correct"])}
        if primary:
            m=np.asarray(moves[start:])
            by_task[task]["protect_erase"]=m.sum(axis=(0,2)).tolist()
    base=estimate(rows,METHODS,"conflict")
    summary={k:base[k] for k in ("n","failed","runs","discordant","random","other_seed","repeat_same","repeat_opposite")}
    summary["methods"]={k:{field:v[field] for field in ("gain","success","own_over_borrowed","correct")}
                        for k,v in base["methods"].items()}
    summary["per_task"]=by_task
    y=np.array([r["failed"] for r in rows])
    paired=y[:,:,1]-y[:,:,0]
    crossed=y[:,::-1,1]-y[:,:,0]
    np.testing.assert_equal(paired.sum(1),crossed.sum(1))
    vote=np.array([r["preference"]["conflict"] for r in rows])[:,None]
    def count(d):
        return [float(((np.abs(d)+d*vote)/2).sum()),int(np.abs(d).sum())]
    summary["coupling"]={"shared":count(paired),"swapped":count(crossed)}
    if primary:
        m=np.array(moves)
        effect=m[:,0].astype(float)-m[:,1]
        rng=np.random.default_rng(791329)
        w=np.ones((8001,len(rows)))
        for t in TASKS:
            ix=np.flatnonzero([r["task"]==t for r in rows])
            w[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),8000)
        boot=w@effect.mean(1)/len(rows)
        cost=np.array(model)
        summary["physical"]=dict(protect=int(m[:,0].sum()),erase=int(m[:,1].sum()),n=int(effect.size),
                      protect_only=int((effect>0).sum()),erase_only=int((effect<0).sum()),
                      gain=float(boot[0]),ci=np.quantile(boot[1:],[.025,.975]).tolist(),
                      model_early_lower=int((cost[:,0,0]<cost[:,0,1]).sum()),
                      model_both_end_improve=int((cost[:,1].max(1)<cost[:,2,1]).sum()),
                      model_both_end_worsen=int((cost[:,1].min(1)>cost[:,2,1]).sum()))
    return summary


if __name__=="__main__":
    result={b:analyse(b) for b in ("support-holdout","equal-source","mean-edit")}
    (DEST/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for b,x in result.items():
        print(b,json.dumps({**{k:x[k] for k in x if k!="methods"},"conflict":x["methods"]["conflict"]}))
