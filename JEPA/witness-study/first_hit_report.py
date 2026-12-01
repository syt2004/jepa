"""Audit the step-by-step replays against their sealed forecasts and old endpoints."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from equal_source_report import TASKS, estimate, load, read_task, read_study

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "first-hit"
METHODS = ("opportunity", "terminal", "margin", "occupancy", "prior")


def sealed(path, sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha.read_text()
    return load(path)


def labels(x, counts):
    end, any_hit = x["terminal"], bool(x["first"])
    counts.update(runs=1, end_fail=int(not end), first_fail=int(not any_hit),
                  recovered=int(not end and any_hit), reverse=int(end and not any_hit),
                  different_flags=int(x["first"] != x["geometric_first"]),
                  outside=int(not x["initial"]), outside_recovered=int(not x["initial"] and not end and any_hit),
                  outside_end_fail=int(not x["initial"] and not end),
                  outside_first_fail=int(not x["initial"] and not any_hit))
    return int(not any_hit)


def paired(batch):
    allrows = {"first": [], "end": []}
    counts = {}
    for task in TASKS:
        source, dest = ROOT / batch / task, OUT / task
        if batch == "equal-source":
            orig, _ = read_task(task)
            prior = "local"
        else:
            orig, _ = read_study(task, source, (932307,569219), ("mean","neighbors","zero","fixed"),
                                 17 if task=="pusht" else 24)
            prior = "mean"
        f = dest / "forecast.json"
        paths = dest / f"paths-{batch}.json"
        predictions = sealed(f, dest/"forecast.sha256")["scores"][batch]
        assert f.stat().st_mtime_ns <= paths.stat().st_mtime_ns
        stats = Counter()
        for old, score, rec in zip(orig, predictions, load(paths), strict=True):
            assert old["episode"] == rec["episode"] == score["episode"] and score["q"]==rec["q"]
            assert all(x["terminal"] and x["first"] for x in rec["before"])
            preference = {k:float(np.sign(np.diff(score[k]).item())) for k in METHODS[:2]}
            preference.update(margin=float(np.sign(np.diff(rec["margin"]).item())),
                              occupancy=float(np.sign(rec["before"][0]["inside"]-rec["before"][1]["inside"])),
                              prior=old["preference"][prior])
            assert all(rec["before"][0]["initial"] == x["initial"] for s in rec["after"] for x in s)
            first = [[labels(x, stats) for x in s] for s in rec["after"]]
            end = [[int(not x["terminal"]) for x in s] for s in rec["after"]]
            assert old["failed"] == end
            for which,y in (("end",end),("first",first)):
                allrows[which].append({**old,"preference":preference,"failed":y})
        counts[task] = dict(stats)
    summary = {}
    for criterion, rows in allrows.items():
        summary[criterion] = estimate(rows, METHODS, "opportunity")
        for v in summary[criterion]["methods"].values():
            del v["error_reduction"]
    return dict(counts=counts, **summary)


def auc(v, y):
    pos, neg = v[y], v[~y]
    if not len(pos) or not len(neg):
        return None
    delta = pos[:,None] - neg
    return float(((delta>0)+0.5*(delta==0)).mean())


def natural():
    result = {}
    for task in TASKS:
        f = ROOT/"factual-support"/task
        rows = load(OUT/task/"paths-natural.json")
        score = sealed(f/"scores.json", f/"frozen-sha256.txt")
        physics = load(f/"factual-support-progress.json")
        stats=Counter()
        for x,p,old in zip(rows,score,physics,strict=True):
            assert x["episode"]==old["episode"]==p["episode"] and x["q"]==p["q"]==old["q"]
            assert x["before"]["first"] and x["before"]["terminal"]
            assert bool(old["failed"]) == (not x["after"]["terminal"])
            labels(x["after"],stats)
        values={"two_images":[p["decoded_motion"] for p in score],
                "margin":[r["errors"][0] for r in physics],
                "occupancy":[-x["before"]["inside"] for x in rows]}
        result[task] = dict(counts=dict(stats))
        for name,field in (("end","terminal"),("first","first")):
            y = np.array([not x["after"][field] for x in rows])
            result[task][name] = {k:auc(np.asarray(v),y) for k,v in values.items()}
    return result


if __name__ == "__main__":
    results = {b:paired(b) for b in ("mean-edit","equal-source")}
    results["natural"] = natural()
    (OUT/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    for batch in ("mean-edit","equal-source"):
        x=results[batch]
        print(batch, x["counts"])
        for key in ("end","first"):
            r=x[key]
            for k,m in r["methods"].items():
                print(key,k,sum(m["correct"]),sum(r["discordant"]),m["gain"],m["own_over_borrowed"])
            print("trajectory - endpoint",r["opportunity_minus"]["terminal"])
    print(results["natural"])
