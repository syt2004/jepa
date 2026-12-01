"""Paired, group-resampled comparisons of trajectory forecasts and sign reversals."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent/"path-margin"


def describe(a):
    valid = np.isfinite(a[1:])
    return dict(point=float(a[0]),ci=np.quantile(a[1:][valid],[.025,.975]).tolist(),
                resamples=int(valid.sum()))


def weights(rows):
    rng = np.random.default_rng(265873)
    w = np.ones((8001,len(rows)))
    envs = sorted({r["task"] for r in rows})
    for task in envs:
        ix = [i for i,r in enumerate(rows) if r["task"]==task]
        groups,codes = np.unique([rows[i]["group"] for i in ix],return_inverse=True)
        w[1:,ix] = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=8000)[:,codes]
    return w


def auc(labels,scores,w):
    pos,neg = labels,~labels
    diff = scores[pos,None]-scores[None,neg]
    numer = ((w[:,pos]@((diff>0)+.5*(diff==0)))*w[:,neg]).sum(1)
    denom = w[:,pos].sum(1)*w[:,neg].sum(1)
    return np.divide(numer,denom,out=np.full(len(w),np.nan),where=denom>0)


def compare(rows):
    w = weights(rows)
    wn = w/w.sum(1,keepdims=True)
    u = np.array([r["actual"] for r in rows])>0
    rev = np.array([r["reflected"] for r in rows])>0
    old = np.array([r["previous"] for r in rows])
    motion = u.astype(float)-rev
    scores = {k:np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    prefer_actual = np.sign(scores["opposite"]-scores["track"])
    orient = (motion*prefer_actual[:,None,:]/2).mean((1,2))
    stats = dict(actual=wn@u.mean((1,2)),reflected=wn@rev.mean((1,2)),
                 actual_minus_reflected=wn@motion.mean((1,2)),sign_gain=wn@orient,
                 sign_over_actual=wn@(orient-motion.mean((1,2))/2))
    out = dict(n=len(rows),runs=int(u.size),actual_only=int((u&~rev).sum()),
               reflected_only=int((rev&~u).sum()),old_flag_disagreement=int(np.sum(u!=(old>0))),
               old_step_disagreement=int(np.sum(np.array([r["actual"] for r in rows])!=old)))
    envs = sorted({r["task"] for r in rows})
    if u.shape[2]==1:
        names = (*scores,"two_images")
        aucs = {k:[] for k in names}
        for task in envs:
            ix = [i for i,r in enumerate(rows) if r["task"]==task]
            reference = json.loads((OUT.parent/"factual-support"/task/"scores.json").read_bytes())
            vals = np.array([reference[rows[i]["q"]]["decoded_motion"] for i in ix])
            assert all(reference[rows[i]["q"]]["episode"]==rows[i]["episode"] for i in ix)
            for k in names:
                s = vals if k=="two_images" else scores[k][ix,0]
                aucs[k].append(auc(~u[ix,0,0],s,w[:,ix]))
        for k,by_env in aucs.items():
            stats["auc_"+k] = np.mean(by_env,axis=0)
        for k in ("line","two_images","margin","opposite","image"):
            stats["auc_track_over_"+k] = stats["auc_track"]-stats["auc_"+k]
        stats["auc_image_over_line"] = stats["auc_image"]-stats["auc_line"]
    else:
        delta = u[:,:,0].astype(float)-u[:,:,1]
        out["discordant"] = int((delta!=0).sum())
        votes = {k:np.sign(v[:,1]-v[:,0]) for k,v in scores.items()}
        main = votes["track"]
        for k,sign in votes.items():
            stats["gain_"+k] = wn@(sign*delta.mean(1)/2)
            stats["track_over_"+k] = wn@((main-sign)*delta.mean(1)/2)
        borrow = np.zeros_like(w)
        for j,r in enumerate(rows):
            peers = [i for i,p in enumerate(rows) if p["task"]==r["task"] and p["group"]!=r["group"]]
            wp = w[:,peers]
            mass = wp.sum(1)
            borrow[:,j] = np.divide(wp@main[peers],mass,out=np.full(len(w),np.nan),where=mass>0)
        valid = np.isfinite(borrow) | (w==0)
        v = np.nansum(wn*(main-borrow)*delta.mean(1)/2,axis=1)
        v[~valid.all(1)] = np.nan
        stats["track_over_borrowed"] = v
        out["ties"] = int(sum(main==0))
        out["correct"] = float(np.sum((abs(delta)+main[:,None]*delta)/2))
    return dict(**out,metrics={k:describe(v) for k,v in stats.items()})


def bounded_stats(rows):
    w = weights(rows)
    w /= w.sum(1,keepdims=True)
    u = np.array([r["actual"] for r in rows])>0
    rev = np.array([r["reflected"] for r in rows])>0
    energy = np.array([r["energy_fraction"] for r in rows])
    return dict(runs=int(u.size),changed_centers=sum(r["changed_center"] for r in rows),
                actual_only=int((u&~rev).sum()),reverse_only=int((rev&~u).sum()),
                actual_minus_reverse=describe(w@(u.astype(float)-rev).mean((1,2))),
                energy_fraction=describe(w@energy.mean((1,2))))


def half_allocation(rows):
    w = weights(rows)
    wn = w/w.sum(1,keepdims=True)
    actual = np.array([r["actual"] for r in rows])>0
    half = np.array([r["half"] for r in rows])>0
    value = (half.astype(float)-actual).mean(1)
    gain = value.mean(1)
    base = wn@actual.mean((1,2))
    random = base+wn@gain/2
    metrics = dict(full=base,all_half=wn@half.mean((1,2)),random_half=random)
    scores = {k:np.array([r["scores"][k] for r in rows]) for k in ("track","image","margin")}
    envs = sorted({r["task"] for r in rows})
    if actual.shape[2]==2:
        contrast = (value[:,0]-value[:,1])/4
        for k,s in scores.items():
            vote = np.sign(s[:,0]-s[:,1])
            metrics[k+"_over_random"] = wn@(vote*contrast)
            if k=="track":
                borrow = np.zeros_like(w)
                for j,r in enumerate(rows):
                    peers = [i for i,p in enumerate(rows) if p["task"]==r["task"] and p["group"]!=r["group"]]
                    wp = w[:,peers]
                    mass = wp.sum(1)
                    borrow[:,j] = np.divide(wp@vote[peers],mass,out=np.full(len(w),np.nan),where=mass>0)
                v = np.nansum(wn*(vote-borrow)*contrast,axis=1)
                v[(~np.isfinite(borrow)&(w>0)).any(1)] = np.nan
                metrics["track_over_borrowed"] = v
    else:
        two_images = []
        refs = {t:json.loads((OUT.parent/"factual-support"/t/"scores.json").read_bytes()) for t in envs}
        for r in rows:
            row = refs[r["task"]][r["q"]]
            assert row["episode"]==r["episode"]
            two_images.append(row["decoded_motion"])
        scores["two_images"] = np.array(two_images)[:,None]
        for k,s in scores.items():
            benefit = np.zeros(len(w))
            for t in envs:
                ids = np.array([i for i,r in enumerate(rows) if r["task"]==t])
                remaining = w[:,ids].sum(1)/2
                for level in np.unique(s[ids,0])[::-1]:
                    tied = ids[s[ids,0]==level]
                    mass = w[:,tied].sum(1)
                    take = np.minimum(remaining,mass)
                    frac = np.divide(take,mass,out=np.zeros_like(take),where=mass>0)
                    benefit += frac*(w[:,tied]@value[tied,0])
                    remaining -= take
                assert np.allclose(remaining,0.)
            metrics[k+"_over_random"] = benefit/w.sum(1)-wn@gain/2
        metrics["track_over_two_images"] = metrics["track_over_random"]-metrics["two_images_over_random"]
    return dict(rescued=int((half&~actual).sum()),lost=int((~half&actual).sum()),
                full_failed=int((~actual).sum()),full_success=int(actual.sum()),metrics={k:describe(v) for k,v in metrics.items()})


if __name__=="__main__":
    rows = [r for f in sorted(OUT.glob("*-trials.json")) for r in json.loads(f.read_bytes())]
    bounded = [r for f in sorted(OUT.glob("*-bounded.json")) for r in json.loads(f.read_bytes())]
    assert len(rows)==len(bounded)==324
    key = lambda r:(r["task"],r["batch"],r["q"],r["episode"])
    assert list(map(key,rows))==list(map(key,bounded))
    for task in sorted({r["task"] for r in rows}):
        records = json.loads((OUT/f"{task}-half.json").read_bytes())
        for r,one in zip([r for r in rows if r["task"]==task],records,strict=True):
            assert all(r[k]==one[k] for k in ("batch","q","episode"))
            r["half"] = one["half"]
    result = {}
    for batch in ("probability","mean-edit","factual-support"):
        subset = [r for r in rows if r["batch"]==batch]
        result[batch] = compare(subset)
        clipped = [r for r in bounded if r["batch"]==batch]
        result[batch]["bounded"] = bounded_stats(clipped)
        result[batch]["half"] = half_allocation(subset)
        result[batch]["tasks"] = {t:compare([r for r in subset if r["task"]==t])
                                  for t in sorted({r["task"] for r in subset})}
        for t,v in result[batch]["tasks"].items():
            v["bounded"] = bounded_stats([r for r in clipped if r["task"]==t])
            v["half"] = half_allocation([r for r in subset if r["task"]==t])
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
