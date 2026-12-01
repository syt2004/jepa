import json
import numpy as np
from cube_expert_summary import HERE,SEEDS


def main():
    rows=json.loads((HERE/"cube-expert-nearby-all.json").read_text())["independent_pairs"]
    runs=[json.loads((HERE/f"cube-expert-nearby-score-{seed}.json").read_text()) for seed in SEEDS]
    ids=[i for r in rows for i in r["episodes"]]
    tight=np.array([r["marker_mm"]<=40 for r in rows])
    out=dict(pairs=len(rows),target_markers_within_40mm=int(tight.sum()),scores={})
    outputs={}
    for name in ("native","endpoint","extra_endpoint","linear_prefix","real_prefix"):
        aligned=[]
        for run in runs:
            d=run["native"] if name=="native" else run["arms"][name]
            assert d["ids"]==ids
            avg=lambda v:np.asarray(v["per_goal"]).mean(1)
            aligned.append(dict(factual=avg(d["model"]),start_only=avg(d["start_only"]),
                displacement=avg(d["centered"]),common_image=np.mean([avg(v) for v in d["common_image"]],0),
                paired_assignment=np.asarray(d["model"]["paired"])))
        outputs[name]={k:np.stack([a[k] for a in aligned]) for k in aligned[0]}
        out["scores"][name]={k:dict(agreement=float(v.mean()),small_marker_gap=float(v[:,tight].mean()))
            for k,v in outputs[name].items()}
    rng=np.random.default_rng(814601)
    draw=rng.integers(len(rows),size=(5000,len(rows)))
    out["effect_vs_endpoint"]={}
    for k in outputs["endpoint"]:
        delta=outputs["real_prefix"][k]-outputs["endpoint"][k]
        out["effect_vs_endpoint"][k]=dict(pp=100*float(delta.mean()),
            ci95_pp=(100*np.quantile(delta.mean(0)[draw].mean(1),[.025,.975])).tolist())
    (HERE/"cube-expert-nearby-score-summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out))


if __name__=="__main__":
    main()
