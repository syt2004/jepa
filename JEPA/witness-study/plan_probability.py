"""Fit a pre-search probability on old runs and test new CEM outcomes for feasible plans."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cem import main as cem
from factual_support import COHORTS, outcomes
from loss import forecast
from physics import environment
from progress_replay import replay
from task_units import FIELD, HERE, error_units, load, model_for, native, readout

OUT = HERE / "probability"
ARMS = ("original", "alternative")
SEEDS = (713413, 824953)


def probability_fit(x, y, n):
    if n == 0:
        return lambda values: np.full(len(values), y.mean())
    x = x[:, :n]
    mean, std = x.mean(axis=0), x.std(axis=0).clip(1e-8)
    design = np.column_stack([np.ones(len(x)), (x - mean) / std])
    weights = np.zeros(n + 1)
    penalty = np.diag([0., *([2.] * n)])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(design @ weights).clip(-35, 35)))
        grad = design.T @ (p-y) + penalty @ weights
        hessian = (design.T * (p*(1-p))) @ design + penalty
        step = np.linalg.solve(hessian, grad)
        weights -= step
        if np.max(abs(step)) < 1e-9:
            break
    def predict(values):
        logit = weights[0] + (values[:, :n] - mean) / std @ weights[1:]
        return 1 / (1 + np.exp(-logit.clip(-35, 35)))
    return predict


@torch.inference_mode()
def features(task, model, decode, pack):
    a = pack["actions"]
    u = torch.tensor((a-pack["mean"])/pack["sd"], dtype=torch.float32).reshape(len(a),5,-1)
    h = torch.from_numpy(pack["start"]).reshape(len(a),1,-1)
    g = decode(pack["goal"].reshape(len(a),-1))
    positions = [decode(h[:,0].numpy())]
    for controls in (torch.zeros_like(u), u):
        positions.append(decode(forecast(model,h,controls).numpy()))
    return np.log1p(np.column_stack([error_units(task,z,g,local=True) for z in positions]))


def test_inputs(task):
    arrays = load(HERE/task)
    subset = np.arange(12,32)
    prior_physics = json.loads((HERE/task/"physics.json").read_bytes())
    assert all(prior_physics[i]["logged_success"] for i in subset)
    ids = set(arrays["eps"][subset])
    for source in HERE.rglob("cem-actions.npy"):
        if task not in source.parts or OUT in source.parents:
            continue
        path = source.parent/"observations.npz"
        with np.load(path) as z:
            already_searched = z["eps"][:len(np.load(source,mmap_mode="r"))]
            assert ids.isdisjoint(already_searched), source
    selected = {k:arrays[k][subset] for k in ("start","goal","eps","actions")}
    for field in (FIELD[task],"qvel"):
        if field in arrays:
            selected[field] = arrays[field][(2*subset[:,None]+[0,1]).ravel()]
    return dict(**selected, mean=arrays["mean"], sd=arrays["sd"])


def check_plan(task, env, push, pack, q, a):
    end = replay(task,env,push,pack,q,a)
    goal = native(task,pack[FIELD[task]][2*q+1])
    err = float(error_units(task,end,goal))
    if task == "pusht":
        success = bool(env.eval_state(goal,end)[0])
    else:
        success = bool(err <= 1 if task=="cube" else err < 1)
    return success, err


def alternatives(task, pack, archive, *, skip_unsuccessful=False):
    env,push = environment(task)
    selected, actions, metadata = [], [], []
    for q,a in enumerate(pack["actions"]):
        ok,err = check_plan(task,env,push,pack,q,a)
        if not ok and skip_unsuccessful:
            metadata.append(dict(q=q,episode=int(pack["eps"][q]),original_error=err,original_failed=True))
            continue
        assert ok, (task,q,err)
        donors = np.random.default_rng(71137+q).choice(len(archive),8,replace=False)
        delta = archive[donors]-a
        rms = np.sqrt(np.mean((delta/pack["sd"])**2,axis=(1,2)))
        order = np.argsort(-rms,kind="stable")
        meta = dict(q=q,episode=int(pack["eps"][q]),original_error=err)
        for fraction in (1.,.5,.25):
            for j in order:
                b = a + fraction*delta[j]
                ok,err = check_plan(task,env,push,pack,q,b)
                if ok and rms[j]>0:
                    selected.append(q)
                    actions.append(b)
                    meta.update(fraction=fraction, rms=float(fraction*rms[j]), alternative_error=err,
                                donor=int(donors[j]))
                    break
            if "fraction" in meta:
                break
        metadata.append(meta)
    return np.asarray(selected,dtype=int), np.asarray(actions), metadata


def fit_archive(task, pack):
    train = [HERE/name/task for name in COHORTS]
    data = [load(src) for src in train]
    ids = np.concatenate([d["eps"] for d in data])
    assert len(np.unique(ids))==len(ids) and set(ids).isdisjoint(pack["eps"])
    if task=="pusht":
        assert set(ids//101).isdisjoint(pack["eps"]//101)
    model = model_for(task,pack["actions"].shape[-1])
    x = np.concatenate([features(task,model,readout(task,[s for s in train if s!=src]),d)
                        for src,d in zip(train,data,strict=True)])
    y = np.concatenate([outcomes(src) for src in train]).astype(float)
    estimators = [probability_fit(x,y,n) for n in range(4)]
    decode = readout(task,train)
    return model,decode,estimators,np.concatenate([d["actions"] for d in data])


def freeze(task):
    folder = OUT/task
    folder.mkdir(exist_ok=True)
    if any(folder.rglob("seed-*.npy")) or any(folder.rglob("prediction-sha256.txt")):
        raise RuntimeError("The CEM evaluation has already started")
    torch.set_num_threads(1)
    pack = test_inputs(task)
    model,decode,estimators,bank = fit_archive(task,pack)
    ix, alt, metadata = alternatives(task,pack,bank)
    (folder/"initial.json").write_text(json.dumps(metadata,indent=2))
    np.savez_compressed(folder/"test.npz",**pack)
    for arm,indices,controls in [(ARMS[0],np.arange(len(pack["eps"])),pack["actions"]),(ARMS[1],ix,alt)]:
        sub = {k:pack[k][indices] for k in ("eps","start","goal")}
        sub.update(actions=controls,mean=pack["mean"],sd=pack["sd"])
        dest = folder/arm
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/"observations.npz",**sub)
        vals = features(task,model,decode,sub) if len(indices) else np.empty((0,3))
        scores = np.column_stack([est(vals) for est in estimators])
        records = [dict(q=int(q),episode=int(sub["eps"][i]),p=scores[i].tolist(),x=vals[i].tolist())
                   for i,q in enumerate(indices)]
        content = json.dumps(records,indent=2,allow_nan=False).encode()
        (dest/"scores.json").write_bytes(content)
        (dest/"frozen-sha256.txt").write_text(hashlib.sha256(content).hexdigest())
    print(task,len(pack["eps"]),len(ix),"frozen",flush=True)


def archived_check(task):
    """Test the unchanged fitted model on previously inspected outcomes, separately."""
    torch.set_num_threads(1)
    fresh = OUT/task
    pack = dict(np.load(fresh/"test.npz"))
    model,decode,estimators,_ = fit_archive(task,pack)
    def estimates(inputs):
        x = features(task,model,decode,inputs)
        return np.column_stack([est(x) for est in estimators])
    p = estimates(pack)
    frozen = json.loads((fresh/"original"/"scores.json").read_bytes())
    np.testing.assert_allclose(p, [r["p"] for r in frozen],atol=1e-10,rtol=1e-10)
    prior = HERE/"factual-support"/task
    old = load(prior)
    assert set(old["eps"]).isdisjoint(pack["eps"])
    if task=="pusht":
        assert set(old["eps"]//101).isdisjoint(pack["eps"]//101)
    full = estimates(old)
    outcomes_file = json.loads((prior/"factual-support-progress.json").read_bytes())
    assert all(r["episode"]==ep and r["logged"] for r,ep in zip(outcomes_file,old["eps"],strict=True))
    y = np.array([r["failed"] for r in outcomes_file])
    from seed_report import auc
    loss = ((full-y[:,None])**2)
    base = dict(n=len(y),failed=int(y.sum()),brier=loss.mean(0).tolist(),
                auc=[auc(v,y) for v in full.T])
    tables = [json.loads((prior/f).read_bytes()) for f in
              ("pair-results.json","pair-seed-181964.json","pair-seed-742191.json")]
    scores,targets = [],[]
    for arm in ("original","reversed"):
        view = load(prior/arm)
        view.update(mean=old["mean"],sd=old["sd"])
        preds = estimates(view)
        for t in tables:
            np.testing.assert_equal(view["eps"],[r[arm]["episode"] for r in t])
        scores.append(preds[:,-1])
        targets.append(np.array([[not r[arm]["success"] for r in t] for t in tables],float).T)
    a,b=scores
    ya,yb=targets
    d=yb-ya
    h=(b-a)[:,None]/2
    side=(1-np.sign(h))/2
    picked=(1-side)*ya+side*yb
    paired=dict(n=len(a),discordant=(d!=0).sum(0).tolist(),
                correct=((abs(d)+np.sign(h)*d)/2).sum(0).tolist(),
                brier_gain=float(np.mean(h*d-h*h)),chosen_success=float(1-picked.mean()),
                random_success=float(1-(ya+yb).mean()/2),original_success=float(1-ya.mean()))
    (fresh/"archive-check.json").write_text(json.dumps(dict(natural=base,paired=paired),indent=2,allow_nan=False))
    print(task,"archive checked",flush=True)


def evaluate(task,seed):
    from filelock import FileLock
    folder = OUT/task
    with FileLock(folder/f"schedule-{seed}.lock"):
        result = folder/f"physical-{seed}.json"
        if result.exists():
            tables = json.loads(result.read_bytes())
            for arm in ARMS:
                sealed = json.loads((folder/arm/"scores.json").read_bytes())
                for score,row in zip(sealed,tables[arm],strict=True):
                    assert all(score[k]==row[k] for k in score) and "failed" in row
            return
        evaluate_once(task,seed)


def evaluate_once(task,seed):
    folder = OUT/task
    with np.load(folder/"test.npz") as f:
        pack = dict(f)
    env,push = environment(task)
    table = {}
    for arm in ARMS:
        folder_arm = folder/arm
        data = (folder_arm/"scores.json").read_bytes()
        assert hashlib.sha256(data).hexdigest()==(folder_arm/"frozen-sha256.txt").read_text()
        rows = json.loads(data)
        if rows:
            stem = folder_arm/f"seed-{seed}"
            if not (stem.with_suffix(".json").is_file() and Path(str(stem)+"-actions.npy").is_file()):
                cem(task,prospective=True,audit_folder=folder_arm,pair_repeat_seed=seed)
            assert (folder_arm/"prediction-sha256.txt").read_text()==hashlib.sha256(data).hexdigest()
            actions = np.load(str(stem)+"-actions.npy")
            for r,a in zip(rows,actions,strict=True):
                assert pack["eps"][r["q"]]==r["episode"]
                ok,err = check_plan(task,env,push,pack,r["q"],a)
                r.update(failed=not ok,error=err)
        table[arm] = rows
    (folder/f"physical-{seed}.json").write_text(json.dumps(table,indent=2,allow_nan=False))
    print(task,seed,"physics complete",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze(sys.argv[2])
    elif sys.argv[1]=="archive":
        archived_check(sys.argv[2])
    else:
        evaluate(sys.argv[2],int(sys.argv[3]))
