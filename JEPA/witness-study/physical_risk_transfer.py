"""Terminal-only and direct-cost controls, with a separate unseen construction."""
import json

import numpy as np
import torch

from physical_risk import BATCHES, OUT, TASKS, features, fit, load


def summarize(rows, keys):
    rng = np.random.default_rng(384921)
    w = np.ones((8001,len(rows)))
    for batch in sorted({r["batch"] for r in rows}):
        for task in TASKS:
            ix = [i for i,r in enumerate(rows) if r["task"]==task and r["batch"]==batch]
            if not ix:
                continue
            groups,code = np.unique([rows[i]["group"] for i in ix],return_inverse=True)
            w[1:,ix] = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=8000)[:,code]
    w /= w.sum(1,keepdims=True)
    gains = {}
    y = np.array([np.mean(r["fail"],axis=0) for r in rows])
    delta = y[:,1]-y[:,0]
    for key in keys:
        gains[key] = np.sign([r[key] for r in rows])*delta/2
    gains["original"] = delta/2
    gains["vs_original"] = gains["trajectory_continuous"]-gains["original"]
    gains["vs_terminal"] = gains["trajectory_continuous"]-gains["terminal_continuous"]
    gains["vs_cost"] = gains["trajectory_continuous"]-gains["direct_cost"]
    stats = {"n":len(rows),"random":float(1-y.mean())}
    for k,v in gains.items():
        draws = w@v
        stats[k] = dict(point=draws[0],ci=np.quantile(draws[1:],[.025,.975]).tolist())
    return stats


if __name__=="__main__":
    torch.set_num_threads(1)
    old = {(r["task"],r["batch"],r["q"]):r for r in load(OUT/"scores.json")}
    master = []
    waits = ("timing","replication")
    for task in TASKS:
        rows,x = features(task,(*BATCHES,*waits))
        for batch in (*BATCHES,"wait"):
            test = np.array([r["batch"] in waits if batch=="wait" else r["batch"]==batch for r in rows])
            excluded = {r["group"] for r,t in zip(rows,test) if t}
            train = np.array([r["batch"] in BATCHES and r["batch"]!=batch and r["group"] not in excluded for r in rows])
            output = fit(x,rows,train,test)
            for j,i in enumerate(np.flatnonzero(test)):
                r = rows[i]
                r.update({k:float(v[j]) for k,v in output.items()},training_queries=int(train.sum()))
                if batch in BATCHES:
                    previous = old[task,batch,r["q"]]
                    np.testing.assert_allclose(r["trajectory_continuous"],previous["trajectory_continuous"],atol=1e-7)
        master.extend(rows)
    keys = ("trajectory_continuous","trajectory_binary","action_continuous","terminal_continuous",
            "terminal_binary","direct_cost")
    splits = {k:(k,) for k in (*BATCHES,*waits)}
    splits.update(earlier=BATCHES,wait=waits)
    result = {k:summarize([r for r in master if r["batch"] in v],keys) for k,v in splits.items()}
    (OUT/"transfer-scores.json").write_text(json.dumps(master,indent=2,allow_nan=False))
    (OUT/"transfer.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for k in splits:
        print(k,{m:round(result[k][m]["point"],4) for m in (*keys,"vs_original","vs_terminal")})
