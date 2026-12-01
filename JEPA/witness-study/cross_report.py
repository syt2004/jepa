"""Separate execution-order and optimizer-source effects on physical failure."""
import json
import sys
from pathlib import Path

import numpy as np


def summarize(rows):
    fields=("early_success","early_edit_in_late","late_edit_in_early","late_success")
    a,b,c,d=np.asarray([[not r[key] for r in rows] for key in fields],dtype=float)
    order=((b-a)+(d-c))/2
    source=((c-a)+(d-b))/2
    np.testing.assert_allclose(order+source,d-a)
    rng=np.random.default_rng(9231)
    draws=rng.integers(len(rows),size=(5000,len(rows)))
    def ci(v):
        return [float(v.mean()),*np.quantile(v[draws].mean(1),[.025,.975]).tolist()]
    return dict(n=len(rows),failures=[int(col.sum()) for col in (a,b,c,d)],
                order=ci(order),source=ci(source),total=ci(d-a),posthoc_mismatch=ci((b+c-a-d)/2))


if __name__=="__main__":
    root=Path(__file__).resolve().parent/("replication" if "--replicate" in sys.argv else "timing")
    tasks={}; all_rows=[]
    for task in ("tworooms","reacher","pusht","cube"):
        rows=json.loads((root/task/"placement-cross.json").read_text())
        diagonal=json.loads((root/task/"placement-results.json").read_text())
        assert all(r[k]==s[k] for r,s in zip(rows,diagonal,strict=True) for k in s)
        if rows: tasks[task]=summarize(rows)
        all_rows.extend(rows)
    result=dict(tasks=tasks,pooled=summarize(all_rows))
    (root/"cross-summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result["pooled"],indent=2))
