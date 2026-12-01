"""Verify frozen predictions and score failure rankings within each environment."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_direction import midranks


SCORES = ("score","total_error","free_response","action_step","goal_motion","tangent_share","bridge")


def auc_pairs(scores, failed):
    x = scores[failed, None] - scores[None, ~failed]
    return (x > 0) + .5*(x == 0)


def summarize(folder, rng, keys=SCORES, timing=False):
    content = (folder/"scores.json").read_bytes()
    assert hashlib.sha256(content).hexdigest() == (folder/"prediction-sha256.txt").read_text()
    predictions = json.loads(content)
    if not timing:
        bridge=(folder/"bridge-scores.json").read_bytes()
        assert hashlib.sha256(bridge).hexdigest()==(folder/"bridge-sha256.txt").read_text()
        for row,extra in zip(predictions,json.loads(bridge),strict=True):
            assert row["q"]==extra["q"]
            row["bridge"]=extra["score"]
    else:
        surrogate=(folder/"surrogate.json").read_bytes()
        assert hashlib.sha256(surrogate).hexdigest()==(folder/"surrogate-sha256.txt").read_text()
        for row,extra in zip(predictions,json.loads(surrogate),strict=True):
            assert row["q"]==extra["q"]
            row["surrogate"]=extra["score"]
    outcomes = json.loads((folder/"cem-physics.json").read_text())
    assert [p["q"] for p in predictions]==[p["q"] for p in outcomes]==list(range(48))
    valid = np.array([p["logged_success"] for p in outcomes])
    failed = np.array([not p["chosen_success"] for p in outcomes])[valid]
    damage = np.array([p["chosen"] - p["logged"] for p in outcomes])[valid]
    report = dict(total=len(valid), eligible=int(valid.sum()), failures=int(failed.sum()))
    npos, nneg = int(failed.sum()), int((~failed).sum())
    if npos and nneg:
        pos = rng.integers(npos,size=(5000,npos))
        neg = rng.integers(nneg,size=(5000,nneg))
    result = {}
    boots = {}
    for key in keys:
        values = np.array([p[key] for p in predictions])[valid]
        assert np.isfinite(values).all()
        order = np.argsort(values,kind="stable")
        lo, hi = np.array_split(order,2)
        corr = np.corrcoef(midranks(values),midranks(damage))[0,1] if np.ptp(damage)>0 else None
        item = dict(low=[int(failed[lo].sum()),len(lo)], high=[int(failed[hi].sum()),len(hi)], rho=corr)
        if timing:
            hits=np.array([r["prior_hits"] for r in outcomes])[valid]
            item["rho_fewer_prior_hits"]=float(np.corrcoef(midranks(values),midranks(-hits))[0,1]) if np.ptp(hits)>0 else None
            item["rho_observed_score"]=float(np.corrcoef(midranks(values),midranks([r["score"] for r,v in zip(predictions,valid) if v]))[0,1])
        if npos and nneg:
            pairs = auc_pairs(values, failed)
            boots[key] = pairs[pos[:,:,None],neg[:,None,:]].mean(axis=(1,2))
            item.update(auc=float(pairs.mean()),ci=np.quantile(boots[key],[.025,.975]).tolist())
            main_pairs=auc_pairs(np.array([p["score"] for p in predictions])[valid],failed)
            item["pair_count"]=int(pairs.size)
            item["main_wins_differing_pairs"]=int((main_pairs>pairs).sum())
            item["baseline_wins_differing_pairs"]=int((main_pairs<pairs).sum())
        result[key] = item
    report["scores"] = result
    return report, boots


def main(timing=False):
    folder = Path(__file__).resolve().parent/("timing" if timing else "prospective")
    keys=("score","reverse","timing","directness","goal_motion","arc","total_error","imagined","surrogate") if timing else SCORES
    rng = np.random.default_rng(731)
    tasks = {}
    resamples = []
    for name in ("tworooms","reacher","pusht","cube"):
        tasks[name],boot = summarize(folder/name,rng,keys,timing)
        if boot:
            resamples.append(boot)
    macro = {}
    for key in keys:
        values = [s["scores"][key]["auc"] for s in tasks.values() if "auc" in s["scores"][key]]
        if not values:
            continue
        samples = np.mean([b[key] for b in resamples],axis=0)
        difference = np.mean([b["score"]-b[key] for b in resamples],axis=0)
        point_diff = np.mean([s["scores"]["score"]["auc"]-s["scores"][key]["auc"] for s in tasks.values() if "auc" in s["scores"][key]])
        macro[key] = dict(auc=float(np.mean(values)),ci=np.quantile(samples,[.025,.975]).tolist(),
                          primary_minus_baseline=float(point_diff),paired_ci=np.quantile(difference,[.025,.975]).tolist())
    (folder/"summary.json").write_text(json.dumps(dict(tasks=tasks,macro=macro),indent=2,allow_nan=False))
    print(json.dumps(macro, indent=2))


if __name__=="__main__":
    import sys
    main("--timing" in sys.argv)
