"""Evaluate frozen probabilities on held-out CEM searches, keeping both seeds per query."""
import hashlib
import json
from pathlib import Path

import numpy as np

from seed_report import TASKS, auc

ROOT = Path(__file__).resolve().parent/"probability"
SEEDS = (713413,824953)


def read(path):
    return json.loads(path.read_bytes())


def collect(task):
    dest = ROOT/task
    metadata = read(dest/"initial.json")
    tables = [read(dest/f"physical-{s}.json") for s in SEEDS]
    arms = {}
    for arm in ("original","alternative"):
        folder = dest/arm
        content = (folder/"scores.json").read_bytes()
        assert hashlib.sha256(content).hexdigest()==(folder/"frozen-sha256.txt").read_text()
        scores = json.loads(content)
        rows = {}
        for a,b,c in zip(scores,tables[0][arm],tables[1][arm],strict=True):
            for k in a:
                assert a[k]==b[k]==c[k]
            rows[a["q"]] = (np.array(a["p"]), np.array([b["failed"],c["failed"]],float))
            assert metadata[a["q"]]["episode"]==a["episode"]
        arms[arm] = rows
    natural,match = [],[]
    for q,(p,y) in arms["original"].items():
        natural.append(dict(q=q,p=p,y=y,loss=((p[:,None]-y)**2).mean(axis=1)))
        if q not in arms["alternative"]:
            continue
        b,yb = arms["alternative"][q]
        np.testing.assert_allclose(p[:3],b[:3],rtol=1e-6,atol=2e-6)
        a_score, b_score = p[-1], b[-1]
        side = (1 + np.sign(a_score-b_score))/2
        selected = (1-side)*y + side*yb
        d = yb-y
        success = [1-a.mean() for a in (selected, (y+yb)/2, y, yb)]
        mid = (a_score+b_score)/2
        gain = (((mid-y)**2+(mid-yb)**2-(a_score-y)**2-(b_score-yb)**2)/2).mean()
        # Subtracting the loss of distinct probabilities from their same-query average.
        h = (b_score-a_score)/2
        np.testing.assert_allclose(gain, h*d.mean()-h**2, atol=1e-12)
        meta = metadata[q]
        margin_side = (1+np.sign(meta["original_error"]-meta["alternative_error"]))/2
        margin_success = 1-float(((1-margin_side)*y+margin_side*yb).mean())
        match.append(dict(q=q,eligible=(d!=0).astype(int), win=(np.sign(b_score-a_score)*d+abs(d))/2,
                          d=d,cross=d.prod(),close=max(meta["original_error"],meta["alternative_error"])<=.25,
                          success=success,side=side,gain=gain,rms=meta["rms"],fraction=meta["fraction"],
                          initial=[meta["original_error"],meta["alternative_error"]],
                          larger_margin_success=margin_success))
    return natural,match


def natural_stats(rows):
    loss = np.stack([r["loss"] for r in rows])
    p = np.stack([r["p"] for r in rows])
    y = np.stack([r["y"] for r in rows])
    rank = np.argsort(-p[:,-1],kind="stable")
    high = rank[:len(rank)//4]
    rest = rank[len(high):]
    return dict(n=len(rows),failed=y.sum(axis=0).astype(int).tolist(),brier=loss.mean(axis=0).tolist(),
                gain=float((loss[:,2]-loss[:,3]).mean()),
                auc=[[auc(s,obs) for obs in y.T] for s in p.T],
                high=[int(y[high].sum()),int(y[high].size)],rest=[int(y[rest].sum()),int(y[rest].size)],
                mean_probability=p.mean(axis=0).tolist())


def pair_stats(rows):
    if not rows:
        return {"n":0}
    d = np.stack([r["d"] for r in rows])
    cross = d.prod(axis=1)
    return dict(n=len(rows),discordant=(d!=0).sum(axis=0).tolist(),
                same=int((cross==1).sum()),flip=int((cross==-1).sum()),
                correct=np.sum([r["win"] for r in rows],axis=0).tolist(),
                success=np.mean([r["success"] for r in rows],axis=0).tolist(),
                brier_gain=float(np.mean([r["gain"] for r in rows])),
                cross=float(cross.mean()),chose_alt=float(sum(r["side"] for r in rows)),
                median_rms=float(np.median([r["rms"] for r in rows])),
                median_initial=np.median([r["initial"] for r in rows],axis=0).tolist(),
                larger_margin_success=float(np.mean([r["larger_margin_success"] for r in rows])),
                fractions=[sum(r["fraction"]==f for r in rows) for f in (1.,.5,.25)])


def bootstrap(cohort):
    rng = np.random.default_rng(918651)
    keys = ("action_gain","neutral_gain","image_gain","action_vs_rate","matched_brier_gain",
            "choice_vs_random","choice_vs_original","choice_vs_alternative","cross")
    draws = np.zeros((12000,len(keys)))
    paired_totals = np.zeros(len(draws))
    aligned = rng.integers(20,size=(len(draws),20))
    aligned_gain = np.zeros(len(draws))
    for natural,matched in cohort.values():
        values = np.stack([r["loss"] for r in natural])
        n = len(natural)
        assert n==20
        take = rng.integers(n,size=(len(draws),n))
        gain = values[:,2]-values[:,3]
        aligned_gain += gain[aligned].mean(axis=1)/len(cohort)
        selected = values[take].mean(axis=1)
        draws[:,:4] += np.column_stack([selected[:,2]-selected[:,3],selected[:,1]-selected[:,2],
                                        selected[:,0]-selected[:,1],selected[:,0]-selected[:,3]])/len(cohort)
        per_query = np.zeros((n,5))
        keep = np.zeros(n)
        for r in matched:
            s = r["success"]
            per_query[r["q"]] = [r["gain"],s[0]-s[1],s[0]-s[2],s[0]-s[3],r["cross"]]
            keep[r["q"]] = 1
        draws[:,4:] += per_query[take].sum(axis=1)
        paired_totals += keep[take].sum(axis=1)
    assert paired_totals.min()>0
    draws[:,4:] /= paired_totals[:,None]
    out = {k:np.quantile(draws[:,j],[.025,.975]).tolist() for j,k in enumerate(keys)}
    out["action_gain_shared_query_resampling"] = np.quantile(aligned_gain,[.025,.975]).tolist()
    return out


def main():
    cohort = {name:collect(name) for name in TASKS}
    tables = {k:dict(natural=natural_stats(a),paired=pair_stats(b)) for k,(a,b) in cohort.items()}
    natural = [v["natural"] for v in tables.values()]
    matched = [r for _,rows in cohort.values() for r in rows]
    result = dict(tasks=tables,macro_brier=np.mean([r["brier"] for r in natural],axis=0).tolist(),
                  high=np.sum([r["high"] for r in natural],axis=0).tolist(),
                  rest=np.sum([r["rest"] for r in natural],axis=0).tolist(),
                  pooled_pairs=pair_stats(matched),close_pairs=pair_stats([r for r in matched if r["close"]]),
                  ci=bootstrap(cohort))
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!="tasks"},indent=2))


if __name__=="__main__":
    main()
