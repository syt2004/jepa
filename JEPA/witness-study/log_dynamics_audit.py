"""Quantify the diagnostic value of seeing the completed edit, including matched-seed outcomes."""
import json

import numpy as np

from path_order import subsets
from physical_risk import OUT,TASKS,load


def summarize(rows):
    rng=np.random.default_rng(572901)
    w=np.ones((8001,len(rows)))
    for batch in sorted({r["batch"] for r in rows}):
        for task in TASKS:
            ix=[i for i,r in enumerate(rows) if r["batch"]==batch and r["task"]==task]
            if ix:
                g,code=np.unique([rows[i]["group"] for i in ix],return_inverse=True)
                w[1:,ix]=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=8000)[:,code]
    w/=w.sum(1,keepdims=True)
    shifted,absolute=np.array([r["post_gain"] for r in rows]).T
    before=np.array([r["before_gain"] for r in rows])
    out={}
    for k,v in {"shift":shifted,"absolute":absolute,"before":before,"after_minus_before":shifted-before}.items():
        boot=w@v
        out[k]=dict(point=boot[0],ci=np.quantile(boot[1:],[.025,.975]).tolist())
    if all("other_seed" in r for r in rows):
        other=np.array([r["other_seed"] for r in rows])
        for k,v in (("other_seed",other),("same_minus_other",shifted-other)):
            boot=w@v
            out[k]=dict(point=boot[0],ci=np.quantile(boot[1:],[.025,.975]).tolist())
    return out


if __name__=="__main__":
    rows=[r for task in TASKS for r in load(OUT/f"teacher-audit-{task}.json")]
    source={(r["task"],r["batch"],r["q"]):r for r in load(OUT/"order-scores.json")}
    for r in rows:
        y=np.array(source[r["task"],r["batch"],r["q"]]["fail"])
        d=(y[:,1]-y[:,0])/2
        if len(d)>1:
            votes=np.sign(np.array(r["score_diff"])[:,0])
            r["other_seed"]=np.mean([vote*v for i,vote in enumerate(votes) for j,v in enumerate(d) if i!=j])
            np.testing.assert_allclose(np.mean(votes*d),r["post_gain"][0],atol=1e-12)
    report={k:summarize(v) for k,v in subsets(rows)}
    report["tasks"]={k:summarize([r for r in rows if r["task"]==k]) for k in TASKS}
    (OUT/"teacher-audit-results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["all"]))
