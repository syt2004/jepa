"""Transfer the already sealed paired observer unchanged to earlier physical cohorts."""
import json

import numpy as np
import torch

from equal_source_report import estimate
from plan_condition import BASE,ROOT,TASK,angle,bank,cases,infer,load,risk


def transfer():
    torch.set_num_threads(1)
    with (BASE/"transition.pt").open("rb") as f:
        net=torch.jit.load(f)
    v=np.load(BASE/"prior.npz")
    eps,h,g,edits,decode=bank()
    excluded=set(v["episodes"])|set(eps)
    scores=[]
    def norms(z):
        return np.median(np.square(z[:,None]-z[None]).sum(-1)[np.triu_indices(len(z),1)])
    hs,gs=norms(h),norms(g)
    for cohort in ("equal-source","mean-edit"):
        _,pack,pairs,actions=cases(TASK,ROOT/cohort)
        positions,goals=[decode(pack[k]) for k in ("start","goal")]
        old=load(ROOT/"first-hit"/TASK/f"paths-{cohort}.json")
        rows=[]
        for i,(p,r) in enumerate(zip(pairs,old,strict=True)):
            q=p["q"]
            assert (q,p["episode"])==(r["q"],r["episode"])
            if p["episode"] in excluded:
                continue
            dist=((pack["start"][q]-h)**2).sum(1)/hs+((pack["goal"][q]-g)**2).sum(1)/gs
            near=np.argsort(dist,kind="stable")[:16]
            x,w=infer(net,v["state"],positions[q],goals[q],actions[i])
            rs=[risk(net,x,a+edits[near],goals[q]) for a in actions[i]]
            d={k:w[k]@(rs[1]-rs[0]) for k in ("both","prior")}
            d.update(own=w["own_b"]@rs[1]-w["own_a"]@rs[0],always_a=1.)
            y=[[int(not a["first"]) for a in s] for s in r["after"]]
            rows.append(dict(task=TASK,episode=p["episode"],preference={k:float(np.sign(a)) for k,a in d.items()},
                             failed=y,error=np.zeros_like(y)))
        res=estimate(rows,("both","prior","own","always_a"),"both")
        scores.append(dict(cohort=cohort,screened=len(pairs),included=[r["episode"] for r in rows],
                           discordant=res["discordant"],methods={k:{j:m[j] for j in ("gain","correct","own_over_borrowed")}
                                                               for k,m in res["methods"].items()}))
    (BASE/"archived-transfer.json").write_text(json.dumps(scores,indent=2,allow_nan=False))
    print([(s["cohort"],len(s["included"]),s["discordant"],[m["correct"] for m in s["methods"].values()]) for s in scores])


if __name__=="__main__":
    transfer()
