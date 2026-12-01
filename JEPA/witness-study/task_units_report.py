"""Compare information available before optimization with two privileged controls."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from audit_direction import midranks
from prospective_report import auc_pairs

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"task-units"
TASKS=("tworooms","reacher","pusht","cube")


def rank_corr(x,y):
    return float(np.corrcoef(midranks(x),midranks(y))[0,1]) if np.ptp(x)>0 and np.ptp(y)>0 else None


def gather(task,fold):
    d=OUT/task
    source=d if fold=="test" else ROOT/fold/task
    read=lambda path:json.loads(path.read_text())
    predictions=read(d/(fold+"-scores.json"))
    physical=read(d/(fold+"-physical.json"))
    chosen=read(d/(fold+"-own.json"))
    actual=read(source/"cem-physics.json")
    costs=read(source/"cem.json")
    if fold=="test":
        content=(source/"scores.json").read_bytes()
        assert content==(source/"test-scores.json").read_bytes()
        assert hashlib.sha256(content).hexdigest()==(d/"prediction-sha256.txt").read_text()==(d/"frozen-sha256.txt").read_text()
        neighbor=d/"neighbor-forecast.json"
        assert hashlib.sha256(neighbor.read_bytes()).hexdigest()==neighbor.with_suffix(".sha256").read_text()
        neighbors=read(neighbor)
    rows=[]
    for p,ph,own,truth in zip(predictions,physical,chosen,actual,strict=True):
        assert p["q"]==ph["q"]==own["q"]==truth["q"]
        assert p["episode"]==ph["episode"]==own["episode"]
        assert truth["logged_success"]==bool(ph["logged"]<1)
        cost=costs[p["q"]]
        assert cost["q"]==p["q"]
        rows.append(dict(eligible=truth["logged_success"],fail=not truth["chosen_success"],
                         image=p["score"],physical=ph["score"],latent=p["latent"],residual=p["residual"],
                         readout=p["readout_error"],own_image=own["score"],own_latent=own["latent"],
                         model_improved=cost["final"]<cost["start"],
                         donor_fails=float(np.mean(np.array(ph["delta"])>=1)),deltas=p["delta"],true_deltas=ph["delta"]))
        if fold=="test":
            near=neighbors[p["q"]]
            assert near["episode"]==p["episode"] and near["q"]==p["q"]
            rows[-1]["neighbor"]=near["score"]
    return rows


def evaluate(folds):
    rng=np.random.default_rng(202603)
    tasks={};boots=[]
    keys=["image","physical","latent","residual","own_image","own_latent"]
    if folds==["test"]:
        keys.append("neighbor")
    for task in TASKS:
        raw=[row for fold in folds for row in gather(task,fold)]
        rows=[r for r in raw if r["eligible"]]
        values=lambda key:np.asarray([r[key] for r in rows])
        y=values("fail")
        n_pos=int(y.sum());n_neg=len(y)-n_pos
        details={}; b={}
        if n_pos and n_neg:
            pos=rng.integers(n_pos,size=(5000,n_pos));neg=rng.integers(n_neg,size=(5000,n_neg))
        for key in keys:
            v=values(key); low,high=np.array_split(np.argsort(v,kind="stable"),2)
            item=dict(low=[int(y[low].sum()),len(low)],high=[int(y[high].sum()),len(high)])
            if n_pos and n_neg:
                mat=auc_pairs(v,y); b[key]=mat[pos[:,:,None],neg[:,None,:]].mean((1,2))
                item.update(auc=float(mat.mean()),ci=np.quantile(b[key],[.025,.975]).tolist())
            details[key]=item
        if b:boots.append(b)
        per_query=[rank_corr(r["deltas"],r["true_deltas"]) for r in rows]
        measurable=[r for r in per_query if r is not None]
        tasks[task]=dict(total=len(raw),valid=len(y),failures=n_pos,scores=details,
                         failure_despite_lower_cost=int((y & values("model_improved")).sum()),
                         donor_failure_rate=float(values("donor_fails").mean()),
                         readout_median_units=float(np.median(values("readout"))),
                         readout_within_one=float((values("readout")<1).mean()),
                         experimental_ranking=rank_corr(values("image"),values("physical")),
                         median_within_query_donor_rho=float(np.median(measurable)) if measurable else None,
                         measurable_donor_rankings=len(measurable))
    macro={}
    for key in keys:
        valid=[t["scores"] for t in tasks.values() if "auc" in t["scores"][key]]
        if not valid: continue
        samples=np.mean([b[key] for b in boots],0)
        delta=np.mean([b[key]-b["latent"] for b in boots],0)
        macro[key]=dict(auc=float(np.mean([v[key]["auc"] for v in valid])),
                        ci=np.quantile(samples,[.025,.975]).tolist(),
                        minus_latent=float(np.mean([v[key]["auc"]-v["latent"]["auc"] for v in valid])),
                        delta_ci=np.quantile(delta,[.025,.975]).tolist())
    contrasts = {}
    for first, second in [("physical", "image"), ("own_image", "image"), ("own_image", "own_latent"),
                          ("neighbor", "image")]:
        if first in macro:
            delta = np.mean([b[first] - b[second] for b in boots], axis=0)
            contrasts[f"{first}_minus_{second}"] = dict(
                difference=macro[first]["auc"] - macro[second]["auc"],
                ci=np.quantile(delta, [.025, .975]).tolist())
    return dict(tasks=tasks,macro=macro,contrasts=contrasts)


def compare_edits():
    """Use the query as the paired sampling unit for all eight donor replays."""
    rng = np.random.default_rng(226117)
    tasks = {}
    samples = []
    for task in TASKS:
        folder = OUT / task
        rows = gather(task, "test")
        matched = json.loads((folder / "test-matched.json").read_text())
        outcomes = []
        for i, (row, control) in enumerate(zip(rows, matched, strict=True)):
            assert i == control["q"]
            assert row["eligible"] == (control["logged"] < 1)
            if row["eligible"]:
                foreign = np.mean(np.asarray(control["delta"]) >= 1)
                outcomes.append([row["fail"], row["donor_fails"], foreign])
        data = np.asarray(outcomes)
        paired = data[:, 2] - data[:, 0]
        draws = paired[rng.integers(len(paired), size=(5000, len(paired)))].mean(axis=1)
        samples.append(draws)
        tasks[task] = dict(valid=len(paired), own=float(data[:, 0].mean()),
                           foreign=float(data[:, 1].mean()), matched=float(data[:, 2].mean()),
                           matched_minus_own=float(paired.mean()),
                           ci=np.quantile(draws, [.025, .975]).tolist())
    return dict(tasks=tasks,
                matched_minus_own=float(np.mean([s["matched_minus_own"] for s in tasks.values()])),
                ci=np.quantile(np.mean(samples, axis=0), [.025, .975]).tolist())


if __name__=="__main__":
    if "--matched" in sys.argv:
        result = compare_edits()
        (OUT / "matched.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result, indent=2))
        sys.exit()
    test="--test" in sys.argv
    result=evaluate(["test"] if test else ["prospective","timing"])
    (OUT/("confirmation.json" if test else "screening.json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result["macro"],indent=2))
