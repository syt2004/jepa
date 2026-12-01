"""Can independent logged futures identify which factual middle correction to write into shared weights?"""
import json
import sys

import numpy as np
import torch

from action_gradient_transfer import summarize as reduction
from action_moment import collect
from action_plane_summary import summarize as accuracy
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from repair_budget import batches, opposite_pairs
from trace_offset import test_sets
from witness_switch import pair_metrics


def witness(model, h, raw, p, target):
    head = model.pred_proj.net[-1]
    p = p.detach().requires_grad_(True)
    action = model.action_encoder(raw)
    history = torch.cat((h[:, :2], p[:, None]), 1)
    f = model.pred_proj.net[:-1](model.predictor(history, action)[:, -1])
    q = head(f)
    residual = target - q.detach()
    backward, = torch.autograd.grad(q, p, residual)
    return f.detach(), residual, backward


@torch.no_grad()
def score(model, test):
    _, h, prev, commands, y, physical = test
    head = model.pred_proj.net[-1]
    p = model.predict(h[:, :2],model.action_encoder(prev))[:, -1]
    n,k,_ = y.shape
    src = torch.cat((h[:, :2],p[:, None]),1).repeat_interleave(k,0)
    act = torch.cat((prev.repeat_interleave(k,0),commands.flatten(0,1)[:,None]),1)
    out = head(collect(model,src,model.action_encoder(act)).float()).reshape_as(y)
    cost = (out[:,:,None].double() - y[:,None].double()).square().mean(-1)
    return (out-y).double().square().mean((1,2)), pair_metrics(cost.numpy(),physical)


def run(task):
    parts = [panel(task, ROOT / x / task / "observations.npz") for x in ("prospective","timing","replication")]
    logs, u = [torch.cat([chunk[i] for chunk in parts]) for i in (0,1)]
    ids = np.concatenate([chunk[2] for chunk in parts])
    tests = test_sets(task,set(ids))
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    w = head.weight.clone()
    with torch.no_grad():
        p = model.predict(logs[:,:2],model.action_encoder(u[:,:2]))[:,-1]
        err = (logs[:,2]-p).norm(dim=1)
        feat,p,d,_,gain,_ = batches(model,logs[:,:3],u[:,:2],u[:,2:3],logs[:,3:4],.1*err.median())
    last, end, middle = witness(model,logs,u[:,:3],p,logs[:,3])
    # On a candidate weight write d_i f_i^T, each independent reader has two first-order responses.
    via_middle = (d @ middle.T) * (feat @ feat.T)
    via_last = (d @ end.T) * (feat @ last.T)
    total = via_middle + via_last
    result = {"training_ids":ids.tolist(),"held":{k:v[0] for k,v in tests.items()},"splits":{}}
    records = {tag:{} for tag in tests}
    for seed in SEEDS:
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
        fit, audit = order[:64], order[64:]
        pairs = fit[err[fit].argsort()]
        # The sum of both paths must match the inner product with the full autograd update.
        with torch.enable_grad():
            head.weight.requires_grad_(True)
            pred = head(feat[audit])
            hist = torch.cat((logs[audit,:2],pred[:,None]),1)
            q = model.predict(hist,model.action_encoder(u[audit,:3]))[:,-1]
            grad, = torch.autograd.grad(q, head.weight, logs[audit,3]-q.detach())
            head.weight.requires_grad_(False)
        exact = ((d[fit] @ grad) * feat[fit]).sum(1)
        torch.testing.assert_close(exact,total[fit][:,audit].sum(1), rtol=.0005,atol=.025)
        shuffled = (d @ middle[audit].roll(1,0).T) * (feat @ feat[audit].T)
        shuffled += (d @ end[audit].roll(1,0).T) * (feat @ last[audit].T)
        priorities = {"both":total[:,audit].mean(1), "last_only":via_last[:,audit].mean(1),
                      "middle_only":via_middle[:,audit].mean(1),"shuffled":shuffled.mean(1),
                      "own_gain":gain[:,0],"own_derivative":total.diag()}
        updates = {}
        for name, values in priorities.items():
            best, _ = opposite_pairs(len(fit),pairs,values)
            updates[name] = d[best].T @ feat[best]
        updates["uniform"] = d[fit].T @ feat[fit]
        # Same total data access. Ordinary joint one-/two-step updates can use all 112 examples.
        updates["two_step_all"] = middle.T @ feat + end.T @ last + (logs[:,2]-p).T @ feat
        # If steering the selected examples is useful, the independent gradient alone is a strong rival.
        updates["witness_gradient"] = grad
        result["splits"][str(seed)] = {"fit":ids[fit].tolist(),"witness":ids[audit].tolist(),
            "max_identity_error":float((exact-total[fit][:,audit].sum(1)).abs().max()),
            "cosine_own_to_shared":float(torch.nn.functional.cosine_similarity(
                updates["own_gain"].flatten(),grad.flatten(),dim=0))}
        for mode, change in updates.items():
            head.weight.copy_(w + .003 * w.norm() * change / change.norm().clamp_min(1e-20))
            for tag,test in tests.items():
                records[tag].setdefault(mode,[]).append(score(model,test))
        head.weight.copy_(w)
    result["comparisons"] = {}
    for tag, series in records.items():
        metrics = {k:[v[1] for v in s] for k,s in series.items()}
        mse = {k:torch.stack([v[0] for v in s]).mean(0) for k,s in series.items()}
        result["comparisons"][tag] = {k:{"mse":reduction(mse[k]-mse["both"],mse[k]),
              "physical":accuracy(metrics,k)["both"]} for k in series if k!="both"}
    (HERE/f"repair-shared-write-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,result["comparisons"]["natural"]["two_step_all"],flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task_name in sys.argv[1:]:
        run(task_name)
