"""Test whether an action's excess demonstration support predicts CEM failures."""
import json
from itertools import permutations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paired-training"
ARMS = {"wait": ("placement-early", "placement-late"),
        "reverse": ("original", "reversed"), "transfer": ("original", "alternative")}


def distance(a, b):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    return np.maximum(0,(a*a).sum(1)[:,None] + (b*b).sum(1) - 2*a@b.T)


def scale(x):
    median = np.median(distance(x,x)[np.triu_indices(len(x),1)])
    assert median > 0
    return median


def views(path, mean, sd):
    with np.load(path / "observations.npz") as data:
        actions = (data["actions"] - mean) / sd
        return data["eps"], tuple(x.reshape(len(actions), -1) for x in
                                  (data["start"], data["goal"], actions))


def support_for(x, bank, bandwidth):
    condition = sum(distance(x[k], bank[k])/bandwidth[k] for k in (0, 1))
    neighbors = np.argsort(condition, axis=1, kind="stable")[:, :8]
    log_sim = -distance(x[2], bank[2])/bandwidth[2]
    local = np.logaddexp.reduce(np.take_along_axis(log_sim, neighbors, axis=1), axis=1) - np.log(8)
    global_ = np.logaddexp.reduce(log_sim, axis=1) - np.log(len(bank[2]))
    return np.stack([local-global_, local, global_], axis=1)


def score(rows, task):
    subset = [r for r in rows if r["task"] == task]
    excluded = {r["group"] for r in subset}
    with np.load(ROOT/"prospective"/task/"observations.npz") as calibration:
        mean,sd = calibration["mean"],calibration["sd"]
    refs = [views(folder,mean,sd) for folder in (ROOT/task, ROOT/"prospective"/task)]
    eps = np.concatenate([e for e, _ in refs])
    groups = eps//101 if task == "pusht" else eps
    keep = ~np.isin(groups, list(excluded))
    assert len(np.unique(eps)) == len(eps) and keep.sum() >= 8
    bank = [np.concatenate([x[k] for _, x in refs])[keep] for k in range(3)]
    bandwidth = [scale(x) for x in bank]
    for split in sorted({r["split"] for r in subset}):
        batch = [r for r in subset if r["split"] == split]
        scores = []
        for arm in ARMS[batch[0]["family"]]:
            path = ROOT/split/task/arm
            ids, x = views(path,mean,sd)
            meta = json.loads((path/"scores.json").read_bytes())
            mapping = {m["q"]:i for i,m in enumerate(meta)}
            idx = [mapping[r["q"]] for r in batch]
            assert ids[idx].tolist() == [r["episode"] for r in batch]
            scores.append(support_for([v[idx] for v in x],bank,bandwidth))
        for r, a, b in zip(batch, *scores, strict=True):
            r["support"] = [a.tolist(), b.tolist()]
    return int(keep.sum())


def describe(values):
    return {"point": float(values[0]), "ci": np.quantile(values[1:], [.025,.975]).tolist()}


def analyze(rows):
    rng = np.random.default_rng(670819)
    weights = np.ones((8001, len(rows)))
    strata = {}
    for i,r in enumerate(rows):
        strata.setdefault((r["task"],r["split"]), []).append(i)
    # Store a group resample count at each member query.
    for ix in strata.values():
        groups, code = np.unique([rows[i]["group"] for i in ix],return_inverse=True)
        counts = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=8000)
        weights[1:,ix] = counts[:,code]
    failure = np.array([np.mean(r["fail"],axis=0) for r in rows])
    gain_a = (failure[:,1]-failure[:,0])/2
    raw = np.array([r["support"][0] for r in rows])-np.array([r["support"][1] for r in rows])
    vote = np.where(abs(raw)<1e-12,0,np.sign(raw))
    # Other-seed contrast for the same query and a different query from the same stratum.
    own = np.zeros(len(rows))
    peer = np.zeros_like(weights)
    repeat = np.array([len(r["fail"])>1 for r in rows])
    for ix in strata.values():
        if not repeat[ix[0]]:
            continue
        y = np.array([rows[i]["fail"] for i in ix])
        d = y[:,:,1]-y[:,:,0]
        for j,i in enumerate(ix):
            eligible = [k for k,other in enumerate(ix) if rows[other]["group"]!=rows[i]["group"]]
            assert eligible
            cross_seed = np.array([(d[:,s]*d[j,t])/2 for s,t in permutations(range(d.shape[1]),2)]).mean(0)
            own[i] = cross_seed[j]
            mass = weights[:,np.array(ix)[eligible]]
            # Empty resampled peer pools have undefined comparisons, omitted for both arms.
            peer[:,i] = np.divide(mass@cross_seed[eligible], mass.sum(1),
                                  out=np.full(len(weights),np.nan),where=mass.sum(1)>0)
    def summarize(mask):
        w = weights[:,mask]
        w = w/w.sum(1,keepdims=True)
        result = {"n": int(mask.sum()),"random_success":float(1-failure[mask].mean()),
                  "always_a_gain":describe(w@gain_a[mask])}
        for j,name in enumerate(("conditional_excess","local","global")):
            gain = vote[mask,j]*gain_a[mask]
            result[name] = {"vs_random":describe(w@gain), "vs_A":describe(w@(gain-gain_a[mask])),
                            "tied":int((vote[mask,j]==0).sum())}
        use = mask & repeat
        if use.any():
            v = weights[:,use]*np.isfinite(peer[:,use])
            v = v/v.sum(1,keepdims=True)
            self_gain = v@own[use]
            peer_gain = (v*np.nan_to_num(peer[:,use])).sum(1)
            result["repeat"] = dict(n=int(use.sum()),same_query=describe(self_gain),
                                    different_query=describe(peer_gain),difference=describe(self_gain-peer_gain))
        return result
    return {key:summarize(np.array([key=="all" or key in (r["family"],r["task"]) for r in rows]))
            for key in ["all",*ARMS,*sorted({r["task"] for r in rows})]}


if __name__=="__main__":
    rows = json.loads((OUT/"inputs.json").read_bytes())
    refs = {task:score(rows,task) for task in sorted({r["task"] for r in rows})}
    stats = analyze(rows)
    for name, data in (("support-scores",rows),("support-summary",dict(bank=refs,results=stats))):
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False))
    print(json.dumps(stats["all"], indent=2))
