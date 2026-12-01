"""Interchange shared plan centers and A/B differences across search seeds."""
import json
import sys

import numpy as np
import torch

from conditional_support import distance, scale
from equal_source import ARMS, DEST, SEEDS, load
from loss import forecast
from physical_risk import OUT, ROOT, model_for
from plan_probability import check_plan
from physics import environment
from support_holdout import group
from unscreened_distillation import gather


def cases(task, destination=DEST):
    folder = destination/task
    with np.load(folder/"test.npz") as src:
        pack = dict(src)
    pairs = [r for r in load(folder/"initial.json") if "fraction" in r]
    arms = []
    for arm in ARMS:
        with np.load(folder/arm/"observations.npz") as src:
            np.testing.assert_equal(src["eps"], [r["episode"] for r in pairs])
            arms.append(src["actions"])
    return folder, pack, pairs, np.stack(arms, axis=1)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def intervene(task):
    folder, pack, pairs, original = cases(task)
    outcomes = [load(folder/f"physical-{s}.json") for s in SEEDS]
    optimized = np.stack([np.stack([np.load(folder/arm/f"seed-{s}-actions.npy") for arm in ARMS],axis=1)
                          for s in SEEDS])
    centers = optimized.mean(axis=2)
    halves = (optimized[:,:,1]-optimized[:,:,0])/2
    nominal = (original[:,1].astype(float)-original[:,0])/2
    env, push = environment(task)
    output = []
    for i, pair in enumerate(pairs):
        q = pair["q"]
        values = []
        for s in (0,1):
            table = {}
            for name, d in (("own",halves[s,i]),("cross",halves[1-s,i]),("initial",nominal[i])):
                plans = np.stack([centers[s,i]-d, centers[s,i]+d])
                if name=="own":
                    np.testing.assert_allclose(plans, optimized[s,i], atol=2e-12, rtol=1e-12)
                    plans = optimized[s,i]
                result = [check_plan(task, env, push, pack, q, u) for u in plans]
                table[name] = dict(error=[r[1] for r in result], failed=[int(not r[0]) for r in result])
                if name=="own":
                    old = [outcomes[s][arm][i] for arm in ARMS]
                    assert all(r["episode"]==pair["episode"] and r["q"]==q for r in old)
                    np.testing.assert_equal(table[name]["failed"],[r["failed"] for r in old])
                    np.testing.assert_allclose(table[name]["error"],[r["error"] for r in old],rtol=1e-8,atol=1e-8)
            values.append(table)
        output.append(dict(q=q,episode=pair["episode"],replay=values))
    save(folder/"center-intervention.json",output)
    print(task, len(output), "pairs, original outcomes verified", flush=True)


@torch.inference_mode()
def score_actions(task, original, starts, goals, mean, sd, rows):
    torch.set_num_threads(1)
    archive = gather(task,load(OUT/f"teacher-{task}.json"))
    eps = np.array([r["episode"] for r in rows])
    assert set(group(task,eps)).isdisjoint(group(task,archive["eps"]))
    h,g = [x.reshape(len(rows),-1) for x in (starts,goals)]
    metric = 0
    for x,ref in ((h,archive["h"]),(g,archive["g"])):
        anchors = ref.reshape(len(ref),-1)
        metric += distance(x,anchors)/scale(anchors)
    near = np.argsort(metric,axis=1,kind="stable")[:,:8]
    fixed = np.random.default_rng(47119).choice(len(archive["eps"]),8,replace=False)
    edit = archive["cem"]-archive["actions"]
    model = model_for(task,len(mean))
    records = []
    for j,row in enumerate(rows):
        record = dict(q=row["q"],episode=row["episode"])
        for name, edits in (("neighbors",edit[near[j]]),("fixed",edit[fixed]),
                            ("mean",edit[near[j]].mean(axis=0,keepdims=True)),
                            ("zero",np.zeros_like(edit[:1]))):
            moves = original[j,:,None]+edits[None]
            u = torch.tensor((moves-mean)/sd,dtype=torch.float32).reshape(2*len(edits),5,-1)
            start = torch.from_numpy(h[j]).reshape(1,1,-1).expand(len(u),1,-1)
            terminal = forecast(model,start,u)
            cost = (terminal-torch.from_numpy(g[j])).square().sum(-1).reshape(2,-1).mean(1)
            record[name] = float(cost[1]-cost[0])
        records.append(record)
    return records


def predict(task):
    folder, pack, pairs, original = cases(task)
    ix = [r["q"] for r in pairs]
    records = score_actions(task,original,pack["start"][ix],pack["goal"][ix],pack["mean"],pack["sd"],pairs)
    save(folder/"shared-edit-predictions.json",records)
    print(task,len(records),"before-search-input scores",flush=True)


def historical(task):
    from cem_direction import names_for
    from physical_risk import BATCHES
    from path_order import WAITS
    rows = [r for r in load(OUT/"order-scores.json") if r["task"]==task]
    with np.load(ROOT/"prospective"/task/"observations.npz") as ref:
        mu,sd = ref["mean"],ref["sd"]
    result = []
    for batch in (*BATCHES,*WAITS):
        subset = [r for r in rows if r["batch"]==batch]
        actions = []
        for arm in names_for(batch):
            p = ROOT/batch/task/arm
            ix = {r["q"]:i for i,r in enumerate(load(p/"scores.json"))}
            indices = [ix[r["q"]] for r in subset]
            with np.load(p/"observations.npz") as arr:
                np.testing.assert_equal(arr["eps"][indices],[r["episode"] for r in subset])
                actions.append(arr["actions"][indices])
                if len(actions)==1:
                    starts,goals = arr["start"][indices],arr["goal"][indices]
                else:
                    np.testing.assert_equal(starts,arr["start"][indices])
                    np.testing.assert_equal(goals,arr["goal"][indices])
        scores = score_actions(task,np.stack(actions,axis=1),starts,goals,mu,sd,subset)
        result.extend([{**s,**{k:r[k] for k in ("task","group","batch","fail")}} for s,r in zip(scores,subset,strict=True)])
    save(DEST/task/"shared-edit-archive.json",result)
    print(task,len(result),"historical pairs",flush=True)


if __name__=="__main__":
    {"replay":intervene,"predict":predict,"archive":historical}[sys.argv[1]](sys.argv[2])
