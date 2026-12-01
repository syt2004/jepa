"""The preregistered Reacher replication, with terminal and early-only contrasts."""
import hashlib
import json

import numpy as np

from equal_source_report import DEST as OLD, TASKS, load

DEST=OLD.parent/"gradient-conflict"


def report(batch):
    data={}
    episode_groups={}
    for task in TASKS:
        folder=DEST/task if batch=="mean-edit" else DEST/task/batch
        fp,meta=folder/"matched-moves.npy",folder/"matched-scores.json"
        assert hashlib.sha256(meta.read_bytes()+fp.read_bytes()).hexdigest()==(folder/"matched.sha256").read_text()
        replay=folder/"full-replay.json"
        assert (folder/"matched.sha256").stat().st_mtime_ns<=replay.stat().st_mtime_ns
        arr=[]
        ids=[]
        for p,r in zip(load(meta),load(replay),strict=True):
            assert (r["episode"],r["q"])==(p["episode"],p["q"])
            ids.append(r["episode"]//101 if task=="pusht" else r["episode"])
            hit=np.array(r["first"])>0
            final=np.array(r["terminal"])
            matched=np.array([x is not None for x in p["arms"]])
            assert np.all(hit>=final) and hit[:,~matched].all() and final[:,~matched].all()
            # A final tie gets half credit. This uses actual model costs before execution.
            pick=np.array([np.sign(x["terminal"][1]-x["terminal"][0]) if x else 0 for x in p["arms"]])
            choice=(hit[0].astype(float)+hit[1]+pick*(hit[0].astype(float)-hit[1]))/2
            arr.append([*hit.sum(1),*final.sum(1),matched.sum(),choice.sum()])
        data[task]=np.array(arr)
        episode_groups[task]=set(ids)
        assert len(set(ids))==len(ids)
    def stats(tasks):
        rng=np.random.default_rng(791329)
        total=np.zeros((8001,6))
        n=0
        for task in tasks:
            arr=data[task]
            total[0]+=arr.sum(0)
            n+=2*len(arr)
            total[1:]+=rng.multinomial(len(arr),np.full(len(arr),1/len(arr)),size=8000)@arr
        df=(total[:,0]-total[:,1])/n
        de=(total[:,2]-total[:,3])/n
        def ci(x):
            return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
        return dict(n=n,counts=total[0,:5].astype(int).tolist(),first=ci(df),terminal=ci(de),early_only=ci(df-de),
                    lower_terminal_selected_hits=float(total[0,5]),early_vs_lower_terminal=ci((total[:,0]-total[:,5])/n))
    return {k:stats(s) for k,s in [(t,[t]) for t in TASKS]+[("other",[t for t in TASKS if t!="reacher"]),("all",TASKS)]},episode_groups


if __name__=="__main__":
    new,groups=report("equal-source")
    old,previous=report("mean-edit")
    for task in TASKS:
        assert groups[task].isdisjoint(previous[task])
    results=dict(replication=new,discovery=old)
    (DEST/"replication-results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    for name,r in results.items():
        print(name,json.dumps(r))
