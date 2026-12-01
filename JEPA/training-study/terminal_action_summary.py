"""Paired uncertainty over starts and initialization-independent training batch seeds."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_bytes())


def summarize(task):
    main = read(f"terminal-action-rescue-{task}.json")
    single = read(f"terminal-action-single-{task}.json")
    for field in ("starts","seeds","baseline","train_pool"):
        assert main[field]==single[field]
    runs = {**main["rows"],**single["rows"]}
    out = {}
    for panel,starts in main["starts"].items():
        assert len(set(starts))==len(starts) and not set(starts)&set(main["train_pool"])
        rng = np.random.default_rng(10177)
        seeds = rng.integers(0,4,(4000,4))
        ix = rng.integers(0,len(starts),(4000,len(starts)))
        panelstats = {}
        for key,field in (("rescue","correct"),("stable","correct"),("all","correct"),
                          ("rescue","margin_change"),("regret",None)):
            if field is None:
                arr = {k:np.array([s[panel][key] for s in r]) for k,r in runs.items()}
                den = np.ones(len(starts))
                scale = 1.
            else:
                arr = {k:np.array([s[panel][key][field] for s in r]) for k,r in runs.items()}
                den = np.asarray(main["baseline"][panel][key]["trials"])
                scale = 100. if field=="correct" else 1.
            norm = den[ix].sum(1)
            keep = norm>0
            assert den.sum()>0
            avg = {k:float(scale*v.mean(0).sum()/den.sum()) for k,v in arr.items()}
            ci = {}
            for a,b in (("gap","blend"),("gap","fair"),("gap","full"),("gap","single"),("full","single")):
                obs = (arr[a]-arr[b])[seeds[:,:,None],ix[:,None,:]].mean(1).sum(1)
                low,high = np.percentile(scale*obs[keep]/norm[keep],[2.5,97.5])
                ci[f"{a}-{b}"] = [avg[a]-avg[b],float(low),float(high)]
            name = key if field is None else f"{key}_{field}"
            panelstats[name] = dict(count=int(den.sum()),starts=int((den>0).sum()),avg=avg,paired=ci)
        out[panel] = panelstats
    return out


def summarize_plans(task):
    d = read(f"terminal-action-plan-{task}.json")
    ref = read(f"transition-physics-{task}.json")
    ids = d["starts"]
    assert ids==ref["groups"] and len(set(ids))==len(ids)
    assert set(ids).isdisjoint(d["train_pool"])
    values = np.asarray(ref["success"])
    rng = np.random.default_rng(10177)
    si = rng.integers(4,size=(4000,4))
    ix = rng.integers(len(ids),size=(4000,len(ids)))
    out = {"n":len(ids),"mixed_success":int(np.any(values!=values[:,:1],1).sum())}
    for metric in ("success","error"):
        r = {k:np.asarray([v[metric] for v in rows]) for k,rows in d["rows"].items()}
        stats = {}
        for a,b in (("gap","blend"),("gap","fair"),("gap","full"),("gap","single"),("full","single")):
            v = r[a]-r[b]
            samples = v[si[:,:,None],ix[:,None,:]].mean((1,2))
            stats[f"{a}-{b}"] = [float(v.mean()),*np.percentile(samples,[2.5,97.5]).tolist()]
        out[metric] = dict(baseline=float(np.mean(d["baseline"]["plan"][metric])),
                           avg={k:float(v.mean()) for k,v in r.items()},paired=stats)
    return out


if __name__=="__main__":
    scores = {k:summarize(k) for k in ("reacher","pusht","cube","tworooms")}
    for k,s in scores.items():
        s["five_steps"] = summarize_plans(k)
        for tag,v in read(f"terminal-oracle-choices-{k}.json").items():
            assert s[tag]["rescue_correct"]["count"]==sum(v["fixed"])
            assert s[tag]["all_correct"]["count"]==sum(v["eligible"])
            e = v["shift_energy"]
            def ratio(num,den):
                num,den = np.array(num),np.array(den)
                ix = np.random.default_rng(2251).integers(len(num),size=(4000,len(num)))
                values = num[ix].sum(1)/den[ix].sum(1)
                return [float(num.sum()/den.sum()),*np.percentile(values,[2.5,97.5]).tolist()]
            s[tag]["oracle"] = {
                "common_energy_fraction":ratio(e["common"],e["all"]),
                "real_over_random_flips":ratio(np.add(v["fixed"],v["broken"]),v["random_sign_flips"]),
                "fixed_fraction_of_initial_errors":ratio(v["fixed"],v["initial_wrong"])}
    (ROOT/"terminal-action-summary.json").write_text(json.dumps(scores,indent=2,allow_nan=False))
