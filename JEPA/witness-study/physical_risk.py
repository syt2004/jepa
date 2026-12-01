"""Test supervision by continuous post-CEM error on wholly held-out cohorts."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from conditional_support import distance, scale
from loss import forecast
from prospective import model_for

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"physical-risk"
TASKS = ("tworooms","reacher","pusht","cube")
BATCHES = ("factual-support","probability","support-holdout")


def load(path):
    return json.loads(path.read_bytes())


def labels(folder, batch):
    if batch=="factual-support":
        arms = ("original","reversed")
        tables = [load(folder/f) for f in ("pair-results.json","pair-seed-181964.json","pair-seed-742191.json")]
        observations = [{r["original"]["q"]: [r[a] for a in arms] for r in tab} for tab in tables]
    else:
        arms = ("original","alternative")
        observations = []
        for f in sorted(folder.glob("physical-*.json")):
            table = load(f)
            a = {r["q"]:r for r in table[arms[0]]}
            observations.append({r["q"]:[a[r["q"]],r] for r in table[arms[1]]})
        assert len(observations)==2
    ids = sorted(observations[0])
    assert all(set(tab)==set(ids) for tab in observations)
    records = []
    for q in ids:
        rows = [tab[q] for tab in observations]
        ep = rows[0][0]["episode"]
        assert all(r["q"]==q and r["episode"]==ep for pair in rows for r in pair)
        fail = [[int(r["failed"] if "failed" in r else not r["success"]) for r in pair] for pair in rows]
        error = np.log1p([[r["error"] for r in pair] for pair in rows])
        records.append(dict(q=q,episode=ep,fail=fail,error=error.tolist()))
    return arms,records


@torch.inference_mode()
def trajectory(model, h, u):
    path = h
    actions = model.action_encoder(u)
    for step in range(5):
        pred = model.predict(path[:,-3:],actions[:,max(step-2,0):step+1])[:,-1:]
        path = torch.cat([path,pred],dim=1)
    return path[:,1:]


@torch.inference_mode()
def features(task, batches=BATCHES):
    ref = ROOT/"prospective"/task/"observations.npz"
    with np.load(ref) as raw:
        mu,sd = raw["mean"],raw["sd"]
    model = model_for(task,len(mu))
    records, parts = [], []
    for batch in batches:
        folder = ROOT/batch/task
        if batch in BATCHES:
            arms, rows = labels(folder,batch)
        else:
            from paired_training import physical
            outcomes = physical(folder,batch)
            arms = ("placement-early","placement-late")
            meta = load(folder/arms[0]/"scores.json")
            with np.load(folder/arms[0]/"observations.npz") as data:
                rows = [dict(q=r["q"],episode=int(ep),fail=outcomes[r["q"]])
                        for r,ep in zip(meta,data["eps"],strict=True) if r["q"] in outcomes]
        views = []
        for arm in arms:
            p = folder/arm
            index = {r["q"]:i for i,r in enumerate(load(p/"scores.json"))}
            ix = [index[r["q"]] for r in rows]
            with np.load(p/"observations.npz") as f:
                np.testing.assert_equal(f["eps"][ix],[r["episode"] for r in rows])
                u = torch.tensor((f["actions"][ix]-mu)/sd,dtype=torch.float32).reshape(len(ix),5,-1)
                h = torch.from_numpy(f["start"][ix]).reshape(len(ix),1,-1)
                g = torch.from_numpy(f["goal"][ix]).reshape(len(ix),1,-1)
            path = trajectory(model,h,u)
            torch.testing.assert_close(path[:2,-1],forecast(model,h[:2],u[:2]),atol=2e-5,rtol=2e-4)
            views.append([x.reshape(len(ix),-1).numpy() for x in (h,g,path-g,u)])
        for k in (0,1):
            np.testing.assert_array_equal(views[0][k],views[1][k])
        parts.append([np.stack([v[k] for v in views],axis=1) for k in range(4)])
        for r in rows:
            r.update(task=task,batch=batch,group=r["episode"]//101 if task=="pusht" else r["episode"])
            records.append(r)
    inputs = [np.concatenate(xs) for xs in zip(*parts)]
    residuals = inputs[2].reshape(len(records),2,5,-1)
    return records,[*inputs,residuals[:,:,-1]]


def pair_kernel(matrix):
    n,m = matrix.shape
    a = matrix.reshape(n//2,2,m//2,2)
    return a[:,1,:,1]-a[:,1,:,0]-a[:,0,:,1]+a[:,0,:,0]


def fit(views, rows, train, test):
    raw = [x.reshape(2*len(rows),-1) for x in views]
    tr = np.repeat(train,2)
    norm = [distance(x,x[tr])/scale(x[tr]) for x in raw]
    visual = (norm[0]+norm[1])/2
    y = np.array([np.mean(r["error"],axis=0) for r,t in zip(rows,train) if t])
    b = np.array([np.mean(r["fail"],axis=0) for r,t in zip(rows,train) if t])
    mean = y.mean(1)
    kernel = np.exp(-visual[::2,::2])
    blind = mean.mean()+kernel[test]@np.linalg.solve(kernel[train]+np.eye(train.sum()),mean-mean.mean())
    result = {"blind":blind,"constant":np.repeat(mean.mean(),test.sum())}
    cost = (views[4][test]**2).sum(-1)
    result["direct_cost"] = cost[:,1]-cost[:,0]
    for k,name in ((2,"trajectory"),(3,"action"),(4,"terminal")):
        mat = pair_kernel(np.exp(-(2*visual+norm[k])/3))
        diag = np.diag(mat[train]).mean()
        assert diag>0
        mat /= diag
        targets = np.column_stack([(v[:,1]-v[:,0]) for v in (y,b)])
        outputs = mat[test]@np.linalg.solve(mat[train]+np.eye(train.sum()),targets)
        result[name+"_continuous"],result[name+"_binary"] = outputs.T
    return result


def statistics(rows):
    gain = {}
    success, duplicate = [], {}
    banks = ("trajectory_continuous","trajectory_binary","action_continuous","action_binary")
    for r in rows:
        err,fail = np.array(r["error"]),np.array(r["fail"])
        err_d,fail_d = err[:,1]-err[:,0],fail[:,1]-fail[:,0]
        success.append(1-fail.mean())
        def add(key,val):
            gain.setdefault(key,[]).append(val)
        add("original_gain",fail_d.mean()/2)
        add("blind_mse",np.mean((r["blind"]-err)**2))
        add("blind_vs_constant_mse",np.mean((r["constant"]-err)**2-(r["blind"]-err)**2))
        for label,diff in (("error",err_d),("failure",fail_d)):
            prod = np.mean([diff[i]*diff[j] for i,j in combinations(range(len(diff)),2)])
            duplicate.setdefault(label,[]).append([prod,np.mean(diff**2)])
        for name in banks:
            score = r[name]
            add(name+"_gain",np.sign(score)*fail_d.mean()/2)
            if name.endswith("continuous"):
                add(name+"_error_mse_gain",np.mean(err_d**2-(err_d-score)**2)/4)
    a = {k:np.asarray(v) for k,v in gain.items()}
    a["random_success"] = np.asarray(success)
    main = a["trajectory_continuous_gain"]
    a.update(vs_original=main-a["original_gain"],vs_binary=main-a["trajectory_binary_gain"],
             vs_action=main-a["action_continuous_gain"],success=main+success)
    out = {}
    for key in ("all",*BATCHES,*TASKS):
        use = np.array([key in ("all",r["task"],r["batch"]) for r in rows])
        group = {}
        for i,r in enumerate(rows):
            if use[i]:
                group.setdefault((r["task"],r["batch"]),[]).append(i)
        w = np.zeros((8001,len(rows)))
        rng = np.random.default_rng(740901)
        for ix in group.values():
            g,code = np.unique([rows[i]["group"] for i in ix],return_inverse=True)
            w[0,ix] = 1
            w[1:,ix] = rng.multinomial(len(g),np.full(len(g),1/len(g)),size=8000)[:,code]
        w /= w.sum(1,keepdims=True)
        def describe(v):
            return dict(point=v[0],ci=np.quantile(v[1:],[.025,.975]).tolist())
        estimates = {k:describe(w@v) for k,v in a.items()}
        for label,vals in duplicate.items():
            numerator,denominator = (w@np.array(vals)).T
            valid = denominator>0
            assert valid[0]
            estimates[label+"_replicable_share"] = dict(
                **describe(numerator[valid]/denominator[valid]),undefined_bootstraps=int((~valid).sum()))
        out[key] = dict(n=int(use.sum()),**estimates)
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    master = []
    for env in TASKS:
        rows,x = features(env)
        for batch in BATCHES:
            test = np.array([r["batch"]==batch for r in rows])
            groups = {r["group"] for r,t in zip(rows,test) if t}
            train = np.array([not t and r["group"] not in groups for r,t in zip(rows,test)])
            assert np.all(~(test & train))
            outputs = fit(x,rows,train,test)
            for j,i in enumerate(np.flatnonzero(test)):
                rows[i].update({k:float(v[j]) for k,v in outputs.items()},training_queries=int(train.sum()))
        master.extend(rows)
    results = statistics(master)
    (OUT/"scores.json").write_text(json.dumps(master,indent=2,allow_nan=False))
    (OUT/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps({s:{k:results[s][k] for k in ("n","trajectory_continuous_gain","vs_original",
          "trajectory_continuous_error_mse_gain","error_replicable_share","failure_replicable_share")}
          for s in ("all",*BATCHES)},indent=2))
