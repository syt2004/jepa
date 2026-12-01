"""Within-query selection and paired intervention statistics for actuator invariance."""
import json
from pathlib import Path

import numpy as np

from path_margin_report import auc,describe,weights

OUT = Path(__file__).resolve().parent/"action-bounds"


def load(p):
    return json.loads(p.read_bytes())


def selected(rows):
    w = weights(rows)
    wn = w/w.sum(1,keepdims=True)
    ok = np.array([r["actual"] for r in rows],int)>0
    diff = (ok[:,:,0].astype(float)-ok[:,:,1])
    result = dict(n=len(rows),discordant=int(np.abs(diff).sum()),random=describe(wn@ok.mean((1,2))))
    for key in ("outward","exposure","reverse"):
        votes = np.sign(np.diff(np.array([r["risk"][key] for r in rows]),axis=1)[:,0])
        outcome = diff.mean(1)/2
        gains = wn@(votes*outcome)
        borrowed = np.zeros(len(w))
        valid = np.ones(len(w),dtype=bool)
        for i,r in enumerate(rows):
            peers = [j for j,p in enumerate(rows) if p["task"]==r["task"] and p["group"]!=r["group"]]
            mass = w[:,peers].sum(1)
            vote = np.divide(w[:,peers]@votes[peers],mass,out=np.zeros_like(mass),where=mass>0)
            valid &= (mass>0)|(w[:,i]==0)
            borrowed += wn[:,i]*vote*outcome[i]
        contrast = gains-borrowed
        contrast[~valid] = np.nan
        result[key] = dict(correct=float(np.sum((np.abs(diff)+votes[:,None]*diff)/2)),
                           gain=describe(gains),own_over_borrowed=describe(contrast))
    if "projected" in rows[0]:
        proj = np.array([r["projected"] for r in rows])>0
        change = proj.astype(float)-ok
        vote = np.sign(np.diff(np.array([r["risk"]["outward"] for r in rows]),axis=1)[:,0])
        # For positive votes A has lower forecast risk, so B is selected to receive the intervention.
        targeted = vote*(change[:,:,1]-change[:,:,0]).mean(1)/4
        result.update(full_success=int(ok.sum()),projected_success=int(proj.sum()),runs=int(ok.size),
                      rescued=int((proj&~ok).sum()),lost=int((~proj&ok).sum()),
                      intervention=describe(wn@change.mean((1,2))),targeted_over_random=describe(wn@targeted))
    return result


def verify_archived():
    records = []
    for f in sorted(OUT.glob("*-archive.json")):
        records += load(f)
    assert len(records)==324
    summaries = {}
    for task in sorted({r["task"] for r in records}):
        rows = [r for r in records if r["task"]==task]
        arms = [a for r in rows for s in r["search"] for a in s]
        outside = [a for a in arms if a["outside"]]
        costs = []
        for split in ("probability","mean-edit","factual-support"):
            folder = OUT.parent/split/task
            sample = [r for r in rows if r["batch"]==split]
            if split=="factual-support":
                costs.append([[(r["q"],r["start"],r["final"]) for r in load(folder/"cem.json")]])
            else:
                names,seeds = ((("original","alternative"),(713413,824953)) if split=="probability" else
                               (("a","b"),(932307,569219)))
                lookups = []
                for seed in seeds:
                    for name in names:
                        loc = folder/name
                        lookup = {m["q"]:v for m,v in zip(load(loc/"scores.json"),load(loc/f"seed-{seed}.json"),strict=True)}
                        lookups.append([(r["q"],lookup[r["q"]]["start"],lookup[r["q"]]["final"]) for r in sample])
                costs.append(lookups)
        improvements,phantoms = [],[]
        grouped = {}
        examples = []
        for split,lookups in zip(("probability","mean-edit","factual-support"),costs,strict=True):
            sample = [r for r in rows if r["batch"]==split]
            for col in lookups:
                assert len(col)==len(sample)
            for i,record in enumerate(sample):
                edits = [arm for pair in record["search"] for arm in pair]
                for s,pair in enumerate(record["search"]):
                    if len(pair)!=2 or any(a["path_delta"]!=0 for a in pair):
                        continue
                    if (pair[0]["first"][0]>0)==(pair[1]["first"][0]>0):
                        continue
                    rdiff = pair[0]["raw"]-pair[1]["raw"]
                    cdiff = pair[0]["clip"]-pair[1]["clip"]
                    if rdiff*cdiff<0 and min(abs(rdiff),abs(cdiff))>1e-4:
                        examples.append(dict(episode=record["episode"],q=record["q"],batch=split,seed_index=s,
                                             raw=[a["raw"] for a in pair],clip=[a["clip"] for a in pair],
                                             first=[a["first"][0] for a in pair]))
                for col,end in zip(lookups,edits,strict=True):
                    q,start,final = col[i]
                    assert q==record["q"]
                    np.testing.assert_allclose(final,end["raw"],rtol=1e-4,atol=1e-4)
                    improvements.append(start-final)
                    phantoms.append(end["clip"]-end["raw"])
                    grouped.setdefault((split,record["group"]),[0.,0.])
                    grouped[split,record["group"]][0] += start-final
                    grouped[split,record["group"]][1] += end["clip"]-end["raw"]
        rng = np.random.default_rng(271931)
        boots = np.zeros((8001,2))
        for split in ("probability","mean-edit","factual-support"):
            vals = np.array([v for k,v in grouped.items() if k[0]==split])
            wn = np.ones((8001,len(vals)))
            wn[1:] = rng.multinomial(len(vals),np.full(len(vals),1/len(vals)),size=8000)
            boots += wn@vals
        fraction = describe(boots[:,1]/boots[:,0])
        def rank(s,k):
            d = s[1][k]-s[0][k]
            return np.sign(d) if abs(d)>1e-4*max(1.,s[1][k],s[0][k]) else 0.
        ranks = [(rank(s,"raw"),rank(s,"clip"),
                  int(s[0]["first"][0]>0)-int(s[1]["first"][0]>0)) for r in rows for s in r["search"] if len(s)==2]
        r,c,y = np.asarray(ranks).T
        mapped = [dict(x,actual=[[a["first"][0] for a in s] for s in x["search"]]) for x in rows]
        natural = [x for x in mapped if x["batch"]=="factual-support"]
        w = weights(natural)
        target = np.array([x["actual"][0][0]==0 for x in natural])
        summaries[task] = dict(runs=len(arms),outside=len(outside),coordinates=sum(a["coordinates"] for a in arms),
            cost_fraction=fraction["point"],cost_fraction_ci=fraction["ci"],
            projected_loses_nominal_gain=int(np.sum(np.array(phantoms)>np.array(improvements))),
            raw_improved=int(np.sum(np.array(improvements)>0)),
            improvement_reversed=int(np.sum((np.array(improvements)>0)&(np.array(phantoms)>np.array(improvements)))),
            example=examples[0] if examples else None,
            outside_coordinates=sum(a["outside"] for a in arms),
            materially_lower=sum(a["clip"]-a["raw"]>1e-4*max(1.,a["clip"],a["raw"]) for a in outside),
            no_clip_relative_difference=max((abs(a["raw"]-a["clip"])/max(1.,a["raw"],a["clip"]) for a in arms if not a["outside"]),default=None),
            identical_path=sum(a["path_delta"]==0 for a in outside),
            max_delta=max((a["path_delta"] for a in outside),default=0.),
            native_disagreements=sum(a["first"][0]!=a["first"][1] for a in arms),
            relative_cost_median=float(np.median([(a["clip"]-a["raw"])/max(a["clip"],1e-12) for a in outside])) if outside else None,
            pairs=len(ranks),rank_flips=int((r*c<0).sum()),discordant=int(abs(y).sum()),
            clip_rescued=int(((r*y<0)&(c*y>0)).sum()),clip_lost=int(((r*y>0)&(c*y<0)).sum()),
            pair_forecasts=selected([x for x in mapped if x["batch"]!="factual-support"]),
            natural_auc={k:describe(auc(target,np.array([x["risk"][k][0] for x in natural]),w))
                         for k in ("outward","exposure","reverse")})
    return summaries


def fresh():
    rows = []
    for task in ("tworooms","reacher"):
        folder = OUT/task
        qs = load(folder/"forecast.json")
        for q in qs:
            if "index" not in q:
                continue
            obs = [load(folder/f'search-{arm}-{q["q"]}.json') for arm in ("raw","projected")]
            assert all(r["episode"]==q["episode"] for r in obs)
            rows.append(dict(**q,task=task,group=q["episode"],actual=[obs[0]["first"]],projected=[obs[1]["first"]]))
    return {"all":selected(rows),**{t:selected([r for r in rows if r["task"]==t]) for t in ("tworooms","reacher")}}


def costs_fresh():
    summaries = {}
    for t in ("tworooms","reacher"):
        rows = load(OUT/f"{t}-fresh-cost.json")
        meta = {r["q"]:r for r in load(OUT/t/"forecast.json")}
        w = weights(rows)
        wn = w/w.sum(1,keepdims=True)
        c = np.array([r["cost"] for r in rows])
        initial,raw,bounded = c[:,0,0],c[:,0,1],c[:,1,1]
        fixed = c[:,1,2]
        artifact,improve = (bounded-raw).mean(1),(initial-raw).mean(1)
        rel = (bounded-raw)/np.maximum(bounded,1e-8)
        trend = np.sign(rel[:,1]-rel[:,0])
        metrics = dict(fraction=describe((wn@artifact)/(wn@improve)),
                       canonical_cost_gain=describe(wn@(bounded-fixed).mean(1)),
                       candidate_canonical_better=int((fixed<bounded).sum()),
                       canonical_worse_than_initial=int((bounded>initial).sum()))
        for key in ("physical_best","physical_end"):
            pos = np.log1p([r[key] for r in rows])
            metrics[key+"_gain"] = describe(wn@(pos[:,1]-pos[:,2]).mean(1))
        for k in ("outward","reverse","exposure"):
            scores = np.array([meta[r["q"]]["risk"][k] for r in rows])
            vote = np.sign(scores[:,1]-scores[:,0])
            metrics[k+"_cost_order"] = describe(wn@(.5+.5*trend*vote))
        summaries[t] = metrics
    return summaries


def pools():
    out = {}
    for t in ("tworooms","reacher","pusht","cube"):
        rows = load(OUT/f"{t}-pool.json")
        assert len(rows)==48
        w = weights(rows)
        wn = w/w.sum(1,keepdims=True)
        h = np.array([r["first"] for r in rows])>0
        out[t] = dict(n=len(rows),hits=h.sum(0).tolist(),best_changed=sum(not r["same_best"] for r in rows),
                      elite_overlap=float(np.mean([r["elite_overlap"] for r in rows])),
                      elite_gain=describe(wn@(h[:,1].astype(float)-h[:,0])),
                      best_gain=describe(wn@(h[:,3].astype(float)-h[:,2])))
    return out


if __name__=="__main__":
    import sys
    what = sys.argv[1]
    functions = {"archive":verify_archived,"fresh":fresh,"pools":pools,"costs":costs_fresh}
    (OUT/f"{what}-summary.json").write_text(json.dumps(functions[what](),
                                                        indent=2,allow_nan=False))
