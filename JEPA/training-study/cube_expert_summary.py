"""Uncertainty by original test episode with training seeds displayed separately."""
import json
import numpy as np
from pathlib import Path

HERE=Path(__file__).resolve().parent
SEEDS=(173,941,2027)


def summarize():
    runs=[json.loads((HERE/f"cube-expert-train-{s}.json").read_text()) for s in SEEDS]
    first=runs[0]
    assert all(r["test_ids"]==first["test_ids"] and r["generating_indices"]==first["generating_indices"] for r in runs)
    names=["native","observed",*first["arms"]]
    bands={"inside":[0,1,2,3],"step5":[4],"step10":[5],"step15":[6]}
    n=len(first["test_ids"])
    draw=np.random.default_rng(98013).integers(n,size=(5000,n))
    table={}
    for name in names:
        group=[r[name] if name in ("native","observed") else r["arms"][name] for r in runs]
        table[name]={key:np.array([g[key] for g in group]) for key in group[0]}
    def measure(arr,cols):
        return arr[:,:,cols].mean(2)
    means={name:{b:{k:float(measure(v,cols).mean()) for k,v in group.items()} for b,cols in bands.items()} for name,group in table.items()}
    # Choose a stop time on the same actually executed trajectory, using only
    # the model's binary success forecast; ties are averaged exactly.
    logged=np.asarray(first["truth_success"],bool)[:,4:]
    mixed=logged.any(1)&~logged.all(1)
    stopping={"informative_episodes":int(mixed.sum()),"random":float(logged[mixed].mean()),"arms":{}}
    per_arm={}
    for name,group in table.items():
        guess=np.logical_xor(group["wrong_success"][:,:,4:]!=0,logged[None])
        best=guess==guess.max(2,keepdims=True)
        acc=(best*logged[None]).sum(2)/best.sum(2)
        per_arm[name]=acc[:,mixed].mean(0)
        stopping["arms"][name]=float(per_arm[name].mean())
    diff=per_arm["real_prefix"]-per_arm["endpoint"]
    boot=np.random.default_rng(77833).integers(len(diff),size=(5000,len(diff)))
    stopping["real_minus_endpoint"]=[float(diff.mean()),*np.quantile(diff[boot].mean(1),[.025,.975]).tolist()]
    comparisons={}
    for control in ("endpoint","extra_endpoint","linear_prefix","native"):
        comparisons[control]={}
        for band,cols in bands.items():
            comparisons[control][band]={}
            for key in table[control]:
                ref=measure(table[control][key],cols); real=measure(table["real_prefix"][key],cols)
                gain=ref-real
                row=gain.mean(0)
                comparisons[control][band][key]=dict(reduction=float(row.mean()),
                    ci95_fixed_seeds=np.quantile(row[draw].mean(1),[.025,.975]).tolist(),
                    per_seed=gain.mean(1).tolist(),test_halves=[float(t.mean()) for t in np.array_split(row,2)],
                    relative_pct=float(100*row.mean()/ref.mean()) if ref.mean() else None)
    audit=[json.loads((HERE/f"cube-expert-audit-{a}-{a+512}.json").read_text()) for a in (0,512)]
    rows=sum([a["episodes"] for a in audit],[])
    assert len({r["episode"] for r in rows})==len(rows)==1024
    totals={k:sum(r[k] for r in rows) for k in ("windows","moving","deviation_10mm","deviation_40mm","out_back","success_runs","disagreements")}
    totals.update(unseen_success_runs_by_phase=np.sum([r["unseen_by_phase"] for r in rows],axis=0).tolist(),
        windows_entering_success=sum(r["success"]["crossed"] for r in rows),
        windows_hiding_success=sum(r["success"]["hidden"] for r in rows),
        episodes_with_40mm_deviation=sum(r["deviation_40mm"]>0 for r in rows))
    result=dict(census=totals,test_episodes=n,seeds=list(SEEDS),steps=first["steps"],means=means,logged_stopping=stopping,
        paired_benefit_of_real_prefix=comparisons)
    events=[json.loads((HERE/f"cube-expert-entry-model-{seed}.json").read_text()) for seed in SEEDS]
    event_truth=np.array(events[0]["native"]["tick"])
    event_ids=events[0]["native"]["ids"]
    assert not set(first["test_ids"])&set(event_ids)
    assert event_ids==list(range(512,640))
    ers=np.random.default_rng(45627).integers(len(event_ids),size=(5000,len(event_ids)))
    event_summary={"n":len(event_ids),"true_tick_hist":np.bincount(event_truth,minlength=6).tolist(),"methods":{},"differences":{}}
    errors={}
    for name in ["native","endpoint","extra_endpoint","linear_prefix","real_prefix"]:
        errors[name]={}
        for style in ("same_start","staggered_native","true_images"):
            errors[name][style]={}
            for setting in ("absolute","known_start","known_ends"):
                values=[]
                for r in events:
                    obj=r["native"] if name=="native" else r["arms"][name]
                    assert obj["ids"]==event_ids and np.array_equal(obj["tick"],event_truth)
                    values.append(obj["methods"][style][setting]["guess"])
                guesses=np.array(values)
                bad=guesses!=event_truth
                errors[name][style][setting]=bad.mean(0)
                event_summary["methods"].setdefault(name,{}).setdefault(style,{})[setting]=dict(
                    wrong_pct=100*float(bad.mean()),missed_pct=100*float((guesses==6).mean()),
                    severe_pct=100*float(((np.abs(guesses-event_truth)>=2)|(guesses==6)).mean()))
    for control in ("endpoint","linear_prefix"):
        gain=100*(errors[control]["same_start"]["absolute"]-errors["real_prefix"]["same_start"]["absolute"])
        event_summary["differences"][control+"_minus_real_prefix_wrong_pp"]=[float(gain.mean()),*np.quantile(gain[ers].mean(1),[.025,.975]).tolist()]
    result["entry_holdout"]=event_summary
    (HERE/"cube-expert-summary.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print(json.dumps(totals))
    for name in names:
        print(name,[(b,round(means[name][b]["latent_mse"],5),round(means[name][b]["displacement_mm"],2),round(100*means[name][b]["wrong_success"],1)) for b in bands])
    for c in comparisons:
        print(c,[(b,[round(x,3) for x in (v["displacement_mm"]["reduction"],*v["displacement_mm"]["ci95_fixed_seeds"])]) for b,v in comparisons[c].items()])


if __name__=="__main__":
    summarize()
