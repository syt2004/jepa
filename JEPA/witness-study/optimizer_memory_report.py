"""Task-stratified episode bootstrap for the two independent analysis cohorts."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "optimizer-memory"


def report(rows):
    n = len(rows)
    hit = np.array([r["after"] for r in rows])>0
    assert all(min(r["before"])>0 for r in rows)
    delta = (hit[:,:,0].astype(float)-hit[:,:,1]).mean(1)/2
    votes = np.sign([r["scores"] for r in rows])
    errors = np.array([r["mse"] for r in rows])
    energy = np.array([r["energy"] for r in rows])
    rng = np.random.default_rng(754192)
    weights = np.ones((8001,n))
    borrowed = np.empty_like(weights)
    for task in sorted({r["task"] for r in rows}):
        ids = np.array([i for i,r in enumerate(rows) if r["task"]==task])
        groups,codes = np.unique([rows[i]["group"] for i in ids],return_inverse=True)
        k = len(groups)
        weights[1:,ids] = rng.multinomial(k,np.full(k,1/k),size=8000)[:,codes]
        w = weights[:,ids]
        for g in range(k):
            peers = codes!=g
            denominator = w[:,peers].sum(1)
            borrowed[:,ids[~peers]] = np.divide(w[:,peers]@votes[ids[peers],2],denominator,
                out=np.full(len(w),np.nan),where=denominator>0)[:,None]
    weights /= weights.sum(1,keepdims=True)
    def estimate(v):
        return [float(v[0]),*np.nanquantile(v[1:],[.025,.975]).tolist()]
    own = weights@(delta*votes[:,2])
    metrics = dict(random_success=weights@hit.mean((1,2)),gain_random=own,
                   gain_uniform=weights@(delta*(votes[:,2]-votes[:,1])),
                   gain_borrowed=own-np.nansum(weights*delta*borrowed,axis=1),
                   gain_fixed_a=own-weights@delta,
                   mse_gain_uniform=weights@(errors[:,1]-errors[:,2]),
                   mse_gain_reversed=weights@(errors[:,3]-errors[:,2]))
    undefined = (~np.isfinite(borrowed)) & (weights>0)
    metrics["gain_borrowed"][undefined.any(1)] = np.nan
    for i,name in enumerate(("identity","uniform","geometry","reversed")):
        metrics["mse_"+name] = weights@errors[:,i]
    for i,name in enumerate(("full","minus_initial","minus_uniform")):
        cov,norm = weights@energy[:,i,0], weights@energy[:,i,1]
        metrics["cov_"+name],metrics["energy_"+name],metrics["repeat_"+name] = cov,norm,cov/norm
    return dict(pairs=n,discordant=int(np.sum(hit[:,:,0]!=hit[:,:,1])),
                choices_changed=int(sum(votes[:,2]!=votes[:,1])),metrics={k:estimate(v) for k,v in metrics.items()})


if __name__=="__main__":
    rows = [r for p in sorted(OUT.glob("*-results.json")) for r in json.loads(p.read_bytes())]
    assert {r["task"] for r in rows}=={"reacher","pusht","cube","tworooms"}
    result = {}
    for split in ("probability","mean-edit"):
        subset = [r for r in rows if r["split"]==split]
        result[split] = report(subset)
        result[split]["tasks"] = {t:report([r for r in subset if r["task"]==t])
                                  for t in sorted({r["task"] for r in subset})}
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for s,r in result.items():
        print(s,r["pairs"],r["discordant"],r["choices_changed"])
        print(json.dumps(r["metrics"],indent=1))
