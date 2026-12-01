"""Report preregistered pre-search choices and repeated-seed physical outcomes."""
import sys
import numpy as np

from alias_start import OUT, PREVIOUS, SEEDS, dump, hash_file, load
from path_margin_report import weights, describe


def coupling(h, w):
    def contrasts(y):
        return y[:,:,0].astype(int)-y[:,:,1]
    d = contrasts(h)
    crossed = h.copy()
    crossed[:,:,1] = crossed[:,::-1,1]
    cross = contrasts(crossed)
    np.testing.assert_equal(d.sum(1),cross.sum(1))
    repeated = d[:,0]*d[:,1]
    rat = w/w.sum(1,keepdims=True)
    return dict(questions=len(d), trials=d.size,
                aligned_discordant=int(np.abs(d).sum()), crossed_discordant=int(np.abs(cross).sum()),
                consistent=int((repeated>0).sum()), reversed=int((repeated<0).sum()),
                exactly_once=int((np.abs(d).sum(1)==1).sum()), neither=int((np.abs(d).sum(1)==0).sum()),
                oracle_gain_aligned=describe(rat@(abs(d).mean(1)/2)),
                oracle_gain_crossed=describe(rat@(abs(cross).mean(1)/2)),
                previous_seed_gain=describe(rat@(repeated/2)))


def summary(rows):
    w = weights(rows)
    rat = w/w.sum(1,keepdims=True)
    h = np.array([r["out"] for r in rows])>0
    d = h[:,:,0].astype(int)-h[:,:,1]
    metrics = dict(coupling=coupling(h,w),random=describe(rat@h.mean((1,2))))
    for k in ("scores","probe"):
        v = np.sign([r[k][0]-r[k][1] for r in rows])
        gain = rat@(v*d.mean(1)/2)
        borrowed = np.zeros(len(w))
        for i,r in enumerate(rows):
            peers = [j for j,s in enumerate(rows) if s["task"]==r["task"] and s["group"]!=r["group"]]
            mass = w[:,peers].sum(1)
            borrowed += rat[:,i]*np.divide(w[:,peers]@v[peers],mass,where=mass>0,
                                            out=np.zeros_like(mass))*d[i].mean()/2
        by_seed = np.sum((abs(d)+v[:,None]*d)/2,axis=0)
        metrics[k] = dict(correct=by_seed.tolist(),discordant=abs(d).sum(0).tolist(),ties=int((v==0).sum()),
                          gain=describe(gain),own_over_borrowed=describe(gain-borrowed))
    releases = np.array([r["release"] for r in rows]).mean((0,1))
    metrics["release"] = releases.tolist()
    metrics["unchanged_physics_plans"] = 2*len(rows)
    return metrics


def archived():
    rows = []
    for task in ("reacher","tworooms","cube","pusht"):
        for r in load(PREVIOUS/f"{task}-archive.json"):
            if len(r["search"])==2:
                out = [[arm["first"][0]>0 for arm in s] for s in r["search"]]
                assert np.shape(out)==(2,2)
                rows.append(dict(task=task,group=r["group"],batch=r["batch"],out=out))
    result={}
    for batch in ("probability","mean-edit"):
        groups=[r for r in rows if r["batch"]==batch]
        result[batch]=coupling(np.array([r["out"] for r in groups]),weights(groups))
    dump(OUT/"archived-seeds.json",result)


def fresh():
    all_rows = []
    for task in ("tworooms","reacher"):
        path = OUT/task
        assert all(hash_file(path/k)==v for k,v in load(path/"seal.json").items())
        for r in load(path/"forecast.json"):
            if "index" in r:
                runs = [load(path/f'search-{s}-{r["q"]}.json') for s in SEEDS]
                assert all(x["episode"]==r["episode"] for x in runs)
                all_rows.append(dict(**r,task=task,group=r["episode"],out=[x["first"] for x in runs]))
    dump(OUT/"summary.json",{t:summary([r for r in all_rows if r["task"]==t or t=="all"])
                             for t in ("tworooms","reacher","all")})


def pools():
    result = {}
    for task in ("tworooms","reacher"):
        rows = [dict(**r,group=r["episode"]) for r in load(OUT/task/"hit-pool.json")]
        w = weights(rows)
        w /= w.sum(1,keepdims=True)
        result[task] = {}
        for k in ("physics","model","first_hit"):
            items = [r["results"][k] for r in rows]
            h = np.array([i["first"] for i in items])>0
            changed = [i["max_state_difference"]>1e-8 for i in items]
            result[task][k] = dict(n=len(rows),hits=h.sum(0).tolist(),both=int(h.all(1).sum()),
                rescued=int((~h[:,0]&h[:,1]).sum()),lost=int((h[:,0]&~h[:,1]).sum()),
                gain=describe(w@(h[:,1].astype(int)-h[:,0])),changed_paths=sum(changed),
                mean_action_rms=float(np.mean([i["action_rms"] for i in items])),
                examples=[r["episode"] for r,item in zip(rows,h,strict=True) if item[0]!=item[1]])
    dump(OUT/"pools-summary.json",result)


if __name__=="__main__":
    {"archived":archived,"fresh":fresh,"pools":pools}[sys.argv[1]]()
