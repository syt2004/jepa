"""Summarize paired schedules; retain the original denominator and discordances."""
import json
from math import comb
from pathlib import Path


def outcome(rows):
    early_only=sum(r["early_success"] and not r["late_success"] for r in rows)
    late_only=sum(r["late_success"] and not r["early_success"] for r in rows)
    n=early_only+late_only
    prob=min(1.,2*sum(comb(n,k) for k in range(min(early_only,late_only)+1))/2**n)
    return dict(eligible=len(rows),early_failed=sum(not r["early_success"] for r in rows),
                late_failed=sum(not r["late_success"] for r in rows),only_late_failed=early_only,
                only_early_failed=late_only,paired_exact_p=prob)


if __name__=="__main__":
    import sys
    root=Path(__file__).resolve().parent/("replication" if "--replicate" in sys.argv else "timing")
    tasks={}
    pooled=[]
    for task in ("tworooms","reacher","pusht","cube"):
        folder=root/task
        source=json.loads((folder/"placement-eligibility.json").read_text())
        rows=json.loads((folder/"placement-results.json").read_text())
        assert len(source)==16 and [r["q"] for r in rows]==[r["q"] for r in source if r["eligible"]]
        tasks[task]=dict(total=len(source),all=outcome(rows),close=outcome([r for r in rows if r["core_close"]]))
        if "--replicate" in sys.argv:
            import numpy as np
            costs=json.loads((folder/"paired-cost-before-replay.json").read_text())
            with np.load(folder/"observations.npz") as data:
                episodes=data["eps"]
            conflict=[]
            all_winners=[]
            for j,row in enumerate(rows):
                before=costs[str(episodes[row["q"]])]
                for side in ("early","late"):
                    run=json.loads((folder/("placement-"+side)/"cem.json").read_text())
                    assert np.isclose(run[j]["start"],before[side],rtol=1e-4,atol=1e-4)
                if row["early_success"]!=row["late_success"]:
                    failed_side="late" if row["early_success"] else "early"
                    riskier=max(before,key=before.get)
                    all_winners.append(failed_side==riskier)
                    if riskier=="early": conflict.append(failed_side=="late")
            tasks[task]["initial_cost_comparison"]=dict(discordant=len(all_winners),cost_correct=sum(all_winners),
                                                        opposite_calls=len(conflict),placement_correct=sum(conflict))
        pooled.extend(rows)
    results=dict(tasks=tasks,pooled=outcome(pooled),close=outcome([r for r in pooled if r["core_close"]]))
    (root/"placement-summary.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
