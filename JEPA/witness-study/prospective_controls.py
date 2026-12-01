"""Paired replays of zero residual and equal-linear-response perturbations."""
import hashlib
import json
from pathlib import Path

import numpy as np

from prospective_report import auc_pairs


def interval(x, rng):
    x = np.asarray(x)
    boot = rng.choice(x,size=(5000,len(x))).mean(axis=1)
    return [float(x.mean()),*np.quantile(boot,[.025,.975]).tolist()]


def measure(folder,rng):
    load = lambda name: json.loads((folder/name).read_text())
    primary = load("cem-physics.json")
    zero = load("centered-physics.json")
    assert all(r["start"]==0 for r in load("centered.json"))
    pairs = [(a,b) for a,b in zip(primary,zero) if a["logged_success"] and b["logged_success"]]
    assert all(a["q"]==b["q"] for a,b in pairs)
    nominal = np.array([not a["chosen_success"] for a,b in pairs])
    centered = np.array([not b["chosen_success"] for a,b in pairs])
    content = (folder/"matched.json").read_bytes()
    assert hashlib.sha256(content).hexdigest()==(folder/"matched-sha256.txt").read_text()
    rows = json.loads(content)
    motions = np.array([r["weak_energy"] for r in rows])
    forecasts = np.array([r["score"] for r in load("scores.json")])
    test = np.array([r["logged_success"] for r in primary])
    failed = np.array([not r["chosen_success"] for r in primary])[test]
    risks = {"diffuse":np.sqrt(motions), "both":np.sqrt(forecasts**2+motions/30)}
    raw = [load(f"matched-{i}-physics.json") for i in range(4)]
    assert all([r["q"] for r in a]==list(range(48)) for a in raw)
    assert all([r["logged_success"] for r in a]==test.tolist() for a in raw)
    distance = np.array([[r["chosen"] for r in a] for a in raw])[:,test]
    wins = np.array([[r["chosen_success"] for r in a] for a in raw])[:,test]
    diff = distance[:2].mean(0)-distance[2:].mean(0)
    actual_free = np.array([[r["free_high"],r["free_low"]] for r in rows])[test]
    match_error = np.abs(actual_free[:,0]-actual_free[:,1])/np.maximum(1e-8,actual_free.mean(1))
    # A sensitivity analysis, not a substitute for the all-query comparison.
    close = match_error<=.10
    return dict(centered=dict(n=len(pairs),natural_fail=int(nominal.sum()),zero_fail=int(centered.sum()),
                              rescued=int((nominal & ~centered).sum()),new_fail=int((~nominal & centered).sum())),
                matched=dict(n=len(diff),physical_difference=interval(diff,rng),positive=int((diff>1e-8).sum()),
                             negative=int((diff< -1e-8).sum()),
                             high_fail=int((~wins[:2]).sum()),low_fail=int((~wins[2:]).sum()),
                             finite_median_relative_mismatch=float(np.median(match_error)),close=int(close.sum()),
                             close_pair_difference=interval(diff[close],rng) if close.any() else None),
                exploratory_auc={k:float(auc_pairs(v[test],failed).mean()) if failed.any() and (~failed).any() else None for k,v in risks.items()})


if __name__=="__main__":
    root=Path(__file__).resolve().parent/"prospective"
    rng=np.random.default_rng(330441)
    report={t:measure(root/t,rng) for t in ("tworooms","reacher","pusht","cube")}
    (root/"controls.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))
