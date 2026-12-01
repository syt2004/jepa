"""Summarize the cost and physical benefits of keeping the edit with its originating plan."""
import json
import sys
from pathlib import Path

import numpy as np

from seed_report import TASKS


def analyze(study):
    root=Path(__file__).resolve().parent/study
    rng=np.random.default_rng(643711)
    total=np.zeros(8)
    boots=np.zeros((12000,8))
    by_task={}
    for task in TASKS:
        records=json.loads((root/task/"swap-corrections.json").read_bytes())
        by_query={}
        for r in records:
            own=int(r["own_success"])
            swap=int(r["swapped_success"])
            advantage=np.sign(r["swapped_cost"]-r["own_cost"])
            group=r["episode"]//101 if task=="pusht" else r["episode"]
            by_query.setdefault((group,r["q"]),[]).append([1,(1+advantage)/2,own,swap,
                    max(own-swap,0),max(swap-own,0),np.log1p(r["swapped_error"])-np.log1p(r["own_error"]),
                    np.log1p(r["swapped_cost"])-np.log1p(r["own_cost"])])
        by_group={}
        for (group,q),v in by_query.items():
            by_group.setdefault(group,[]).append(np.mean(v,axis=0))
        group_sums=np.array([np.sum(v,axis=0) for v in by_group.values()])
        point=group_sums.sum(0)
        total+=point
        boots+=group_sums[rng.integers(len(group_sums),size=(len(boots),len(group_sums)))].sum(1)
        by_task[task]=dict(queries=len(by_query),executions=len(records),means=(point[1:]/point[0]).tolist(),
                           own_only=sum(r["own_success"] and not r["swapped_success"] for r in records),
                           swapped_only=sum(r["swapped_success"] and not r["own_success"] for r in records))
    boot=boots[:,1:]/boots[:,:1]
    info=dict(tasks=by_task,mean=(total[1:]/total[0]).tolist(),
              ci=np.quantile(boot,[.025,.975],axis=0).tolist(),
              success_advantage=float((total[2]-total[3])/total[0]),
              success_advantage_ci=np.quantile(boot[:,1]-boot[:,2],[.025,.975]).tolist())
    (root/"swap-summary.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(json.dumps(info))


if __name__=="__main__":
    analyze(sys.argv[1])
