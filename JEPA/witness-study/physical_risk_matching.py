"""Compare a selection with a same-task, same-construction selection borrowed from a different query."""
import json

import numpy as np

from physical_risk import BATCHES,OUT,TASKS,load


def calculate(rows, metric):
    rng = np.random.default_rng(769261)
    w = np.ones((8001,len(rows)))
    paired = np.empty_like(w)
    delta = np.array([np.mean(np.diff(r["fail"],axis=1)) for r in rows])
    score = np.sign([r[metric] for r in rows])
    for batch in sorted({r["batch"] for r in rows}):
        for task in TASKS:
            ix = np.array([i for i,r in enumerate(rows) if r["task"]==task and r["batch"]==batch])
            if not len(ix):
                continue
            ids,code = np.unique([rows[i]["group"] for i in ix],return_inverse=True)
            assert len(ids)>1
            w[1:,ix] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=8000)[:,code]
            for j,i in enumerate(ix):
                others = ix[code!=code[j]]
                mass = w[:,others].sum(1)
                peer = np.divide(w[:,others]@score[others], mass,
                                 out=np.full_like(mass,np.nan),where=mass>0)
                paired[:,i] = (score[i]-peer)*delta[i]/2
    weights = w*np.isfinite(paired)
    estimates = (np.nan_to_num(paired)*weights).sum(1)/weights.sum(1)
    return dict(point=estimates[0],ci=np.quantile(estimates[1:],[.025,.975]).tolist())


if __name__=="__main__":
    scores = load(OUT/"log-scores.json")
    splits = {"all":(*BATCHES,"timing","replication"),"initial":BATCHES,
              "wait":("timing","replication"),"final":("support-holdout",)}
    result = {k:{m:calculate([r for r in scores if r["batch"] in batches],m)
                 for m in ("trajectory_continuous","terminal_continuous","direct_cost","log_bridge")}
              for k,batches in splits.items()}
    (OUT/"matched-selection.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v["trajectory_continuous"] for k,v in result.items()}))
