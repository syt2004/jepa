import json
import numpy as np
from cube_expert_summary import HERE,SEEDS


def run():
    runs=[json.loads((HERE/f"cube-expert-goal-cost-{s}.json").read_text()) for s in SEEDS]
    ids=runs[0]["native"]["ids"]
    assert ids==list(range(320,512))
    informative=np.array(runs[0]["native"]["model"]["eligible"],bool)
    mm=np.asarray(runs[0]["native"]["physical_mm"])
    early=(mm[:,:4].min(1)<=40)&(mm[:,:4].max(1)>40)
    rng=np.random.default_rng(873518)
    out=dict(test_episodes=len(ids),informative=int(informative.sum()),before_goal_informative=int(early.sum()),
        stop_at_20_errors_in_informative=int((mm[early,3]>40).sum()),arms={},paired_delta={})
    metrics={}
    for arm in ("observed","native","endpoint","extra_endpoint","linear_prefix","real_prefix"):
        observations=[]
        for run in runs:
            block=run["native"] if arm in ("native","observed") else run["arms"][arm]
            assert block["ids"]==ids and np.array_equal(block["model"]["eligible"],informative)
            v=block["observed" if arm=="observed" else "model"]
            early_pick=np.asarray(v["cost"])[early,:4].argmin(1)
            miss_early=(mm[early][np.arange(early.sum()),early_pick]>40).astype(float)
            observations.append(dict(wrong_stop=np.array(v["outside"],float),
                wrong_stop_excluding_goal_informative=miss_early,
                stop_distance_mm=np.array(v["stop_miss_mm"]),
                failed_pair_ranking=1-np.array(v["successful_over_unsuccessful"])[informative],
                wrong_nearest_goal=1-np.array(v["near_goal_correct"]),
                wrong_random_goal=1-np.array(v["random_goal_correct"])))
        metrics[arm]={k:np.stack([r[k] for r in observations]) for k in observations[0]}
        out["arms"][arm]={k:float(a.mean()) for k,a in metrics[arm].items()}
    for control in ("endpoint","extra_endpoint","linear_prefix"):
        out["paired_delta"][control]={}
        for metric,real in metrics["real_prefix"].items():
            diff=(metrics[control][metric]-real)
            avg=diff.mean(0)
            boot=rng.integers(len(avg),size=(5000,len(avg)))
            out["paired_delta"][control][metric]=dict(reduction=float(avg.mean()),
                ci95=np.quantile(avg[boot].mean(1),[.025,.975]).tolist(),individual=diff.mean(1).tolist())
    (HERE/"cube-expert-goal-cost-summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out["arms"]))
    print(json.dumps(out["paired_delta"]["endpoint"]))


if __name__=="__main__":
    run()
