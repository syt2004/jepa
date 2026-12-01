"""Check whether the demonstration index recognizing its own donor drives the decision."""
import json
import sys

import numpy as np

from conditional_support import ROOT, scale, support_for, views
from support_holdout import DEST, TASKS, group, old_paths
from plan_probability import COHORTS
from support_holdout_report import collect, summarize


def scores(task, query_rows, archive=False):
    folder = (ROOT/"probability" if archive else DEST)/task
    with np.load(folder/"test.npz") as data:
        eps,mean,sd = data["eps"],data["mean"],data["sd"]
    donor_ids = []
    for split in COHORTS:
        with np.load(ROOT/split/task/"observations.npz") as d:
            allowed = np.ones(len(d["eps"]),bool) if archive else ~np.isin(group(task,d["eps"]),group(task,eps))
            donor_ids.extend(d["eps"][allowed])
    old = json.loads((ROOT/"paired-training"/"inputs.json").read_bytes())
    exclude = {r["group"] for r in old if r["task"]==task}
    refs = [views(p,mean,sd) for p in old_paths(task)[:2]]
    groups = group(task,np.concatenate([ids for ids,_ in refs]))
    keep = ~np.isin(groups,list(exclude))
    bank = [np.concatenate([x[k] for _,x in refs])[keep] for k in range(3)]
    bandwidth = [scale(x) for x in bank]
    initial = json.loads((folder/"initial.json").read_bytes())
    selected = [r for r in initial if "fraction" in r]
    assert [r["q"] for r in query_rows]==[r["q"] for r in selected]
    arms = []
    for name in ("original","alternative"):
        path = folder/name
        indices = {r["q"]:j for j,r in enumerate(json.loads((path/"scores.json").read_bytes()))}
        index = [indices[r["q"]] for r in selected]
        arms.append([v[index] for v in views(path,mean,sd)[1]])
    present = flips = 0
    for i,(q,r) in enumerate(zip(query_rows, selected, strict=True)):
        mask = groups[keep]!=group(task,donor_ids[r["donor"]])
        present += int(not mask.all())
        old_score = np.array(q["support"])
        values = []
        for x,expected in zip(arms,old_score,strict=True):
            row = [v[i:i+1] for v in x]
            np.testing.assert_allclose(support_for(row,bank,bandwidth)[0],expected,atol=1e-10)
            values.append(support_for(row,[v[mask] for v in bank],bandwidth)[0])
        flips += int(np.sign(values[0][0]-values[1][0])!=np.sign(old_score[0,0]-old_score[1,0]))
        q["support"] = np.array(values).tolist()
    return dict(donor_present=present,flips=flips)


if __name__=="__main__":
    archive = "archive" in sys.argv[1:]
    if archive:
        rows = [r for r in json.loads((ROOT/"paired-training"/"support-scores.json").read_bytes())
                if r["family"]=="transfer"]
        counts = {t:dict(attempts=20,paired=sum(r["task"]==t for r in rows)) for t in TASKS}
    else:
        rows,counts = collect()
    info = {t:scores(t,[r for r in rows if r["task"]==t],archive) for t in TASKS}
    result = summarize(rows,counts)
    result["exclusions"] = info
    target = (ROOT/"paired-training" if archive else DEST)/"donor-check.json"
    target.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(info,result["results"]["all"]["conditional_gain"])
