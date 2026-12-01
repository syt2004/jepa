"""Compare crossed physical interventions and pre-search choices on identical pairs."""
import json
from pathlib import Path

import numpy as np

from equal_source_report import read_task, TASKS


OUT = Path(__file__).resolve().parent/"equal-source"
NAMES = {"center":"保留当前搜索中心","contrast":"保留当前搜索的两臂差异",
         "initial":"当前搜索中心配初始差异","other":"另一颗种子的真实终点误差",
         "neighbors":"共同八条相似历史修改","fixed":"固定八条历史修改",
         "mean":"共同八条修改的均值","zero":"零修改（原 LeWM 代价）"}


def read(task):
    p = OUT/task
    outcomes, _ = read_task(task)
    replay = json.loads((p/"center-intervention.json").read_bytes())
    scores = json.loads((p/"shared-edit-predictions.json").read_bytes())
    rows = []
    for recorded, intervention, pred in zip(outcomes,replay,scores,strict=True):
        assert recorded["episode"]==intervention["episode"]==pred["episode"] and intervention["q"]==pred["q"]
        y = np.array(recorded["failed"])
        diff = y[:,1]-y[:,0]
        v = intervention["replay"]
        def rank(kind):
            e = np.array([one[kind]["error"] for one in v])
            return np.sign(e[:,1]-e[:,0])
        ranks = {"center":rank("cross"),"contrast":rank("cross")[::-1],
                 "initial":rank("initial"), "other":rank("own")[::-1]}
        ranks.update({k:np.full(2,np.sign(pred[k])) for k in ("neighbors","fixed","mean","zero")})
        vals = {k:vote*diff/2 for k,vote in ranks.items()}
        # A positive vote prefers A. Correct ties receive half credit.
        hits = {k:((np.abs(diff)+vote*diff)/2).sum() for k,vote in ranks.items()}
        rows.append(dict(task=task,delta=diff,gain=vals,hits=hits,choice=ranks["neighbors"][0],
                         physical={kind:np.array([one[kind]["failed"] for one in v]) for kind in ("own","cross","initial")}))
    return rows


def describe(rows):
    n=len(rows)
    d=np.stack([r["delta"] for r in rows])
    sign=np.array([r["choice"] for r in rows])
    rng=np.random.default_rng(517913)
    w=np.ones((8001,n))
    peer_gain=np.zeros(len(w))
    own_gain=np.zeros(len(w))
    peer_n=np.zeros(len(w))
    for task in TASKS:
        ix=np.flatnonzero([r["task"]==task for r in rows])
        if not len(ix):
            continue
        counts=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=8000)
        w[1:,ix]=counts
        wt=w[:,ix]
        other=wt.sum(1,keepdims=True)-wt
        eligible=wt*(other>0)
        peer=np.divide((wt@sign[ix])[:,None]-wt*sign[ix],other,out=np.zeros_like(wt),where=other>0)
        peer_gain+=(eligible*peer*d[ix].mean(1)/2).sum(1)
        own_gain+=(eligible*sign[ix]*d[ix].mean(1)/2).sum(1)
        peer_n+=eligible.sum(1)
    def ci(b):
        return [float(b[0]),*np.quantile(b[1:],[.025,.975]).tolist()]
    gains={k:w@np.array([r["gain"][k].mean() for r in rows])/n for k in NAMES}
    comparisons={f"{a}-{b}":ci(gains[a]-gains[b]) for a,b in
                 (("center","contrast"),("center","other"),("contrast","other"),("neighbors","fixed"),
                  ("neighbors","zero"),("neighbors","mean"))}
    return dict(n=n,discordant=int(np.abs(d).sum()), hits={k:float(sum(r["hits"][k] for r in rows)) for k in NAMES},
        gains={k:ci(v) for k,v in gains.items()},comparisons=comparisons,
        own_minus_peer=ci(((own_gain-peer_gain)/np.maximum(peer_n,1))[peer_n>0]),
        failed={k:int(sum(r["physical"][k].sum() for r in rows)) for k in ("own","cross","initial")})


if __name__=="__main__":
    rows=[r for task in TASKS for r in read(task)]
    result={task:describe([r for r in rows if r["task"]==task]) for task in TASKS}
    result["all"]=describe(rows)
    (OUT/"center-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    from path_order import summarize, subsets
    from physical_risk_matching import calculate
    history = [r for task in TASKS for r in json.loads((OUT/task/"shared-edit-archive.json").read_bytes())]
    assert len(history)==262
    archive = {k:dict(scores=summarize(v,("neighbors","mean","zero","fixed"),[("mean","zero"),("mean","neighbors")]),
                      peer={m:calculate(v,m) for m in ("mean","neighbors")}) for k,v in subsets(history)}
    (OUT/"center-archive-results.json").write_text(json.dumps(archive,indent=2,allow_nan=False))
    print(json.dumps(result["all"]))
