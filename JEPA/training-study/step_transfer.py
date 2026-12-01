"""Counterfactual AdamW steps from identical optimizer states, using untouched episodes for outcomes."""
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from reflect_update import HERE, ROOT, TASKS, SEEDS, model_for, panel, equal_loss_update, unit
from update_report import improvement
from batch_ellipse import batch_update


def run(task, check_solver=False):
    parts = [panel(task, ROOT / name / task / "observations.npz")
             for name in ("prospective", "timing", "replication")]
    z, raw = (torch.cat([p[j] for p in parts]) for j in (0, 1))
    ids = np.concatenate([p[2] for p in parts])
    test_z, test_raw, test_ids = panel(task, HERE / f"fresh-{task}.npz")
    indices = np.random.default_rng(5538063).permutation(len(ids))
    hold, train = indices[:32], indices[32:]
    test_z = torch.cat([test_z, z[hold]])
    test_raw = torch.cat([test_raw, raw[hold]])
    test_ids = np.r_[test_ids, ids[hold]]
    assert len(np.unique(np.r_[ids[train], test_ids])) == len(train)+len(test_ids)
    z, raw = z[train], raw[train]
    model = model_for(task, raw.shape[-1]//5).requires_grad_(False)
    a, test_a = model.action_encoder(raw), model.action_encoder(test_raw)
    head = model.pred_proj.net[-1]
    original = {k:v.clone() for k,v in head.state_dict().items()}
    def features(x, actions):
        hidden = model.predictor(x, actions)
        return model.pred_proj.net[:-1](hidden.flatten(0,1)).reshape(len(x), x.shape[1], -1)
    def dataset(x, actions):
        return torch.stack([features(x[:, j:j+3], actions[:, j:j+3]) for j in range(3)], 1)
    with torch.no_grad():
        h, test_h = dataset(z,a), dataset(test_z,test_a)
    def apply_head(feat, weights):
        return F.linear(feat, weights[:, :-1], weights[:, -1])
    def read_features(x, mid, actions):
        return features(torch.cat([x[:, :2], mid[:, None]],dim=1),actions)[:, -1]
    def parameter_matrix():
        return torch.cat([head.weight, head.bias[:,None]],dim=1)
    # Same three windows on each evaluation episode. Average windows before inference.
    tx = torch.stack([test_z[:, j:j+4] for j in range(3)], 1).flatten(0,1)
    ta = torch.stack([test_a[:, j:j+3] for j in range(3)], 1).flatten(0,1)
    th = test_h.flatten(0,1)
    @torch.no_grad()
    def outcomes(x, actions, feats, base, update):
        candidate = base + update
        pred = apply_head(feats, candidate)
        next_feat = read_features(x, pred[:, 1], actions)
        return {"one":(pred-x[:,1:]).square().mean((1,2)),
                "writer":(apply_head(next_feat,base)-x[:,3]).square().mean(-1),
                "shared":(apply_head(next_feat,candidate)-x[:,3]).square().mean(-1)}
    pack = {"ids":test_ids.tolist(),"train_ids":ids[train].tolist(),"checks":[]}
    head.requires_grad_(True)
    # Advance ordinary AdamW regardless of candidate scores.
    for seed in SEEDS:
        head.load_state_dict(original)
        opt = torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
        rng = torch.Generator().manual_seed(seed+315)
        for step in range(1,73):
            batch = torch.randint(len(train),(16,),generator=rng)
            off = torch.randint(3,(16,),generator=rng)
            t = off[:,None]+torch.arange(4)
            x, actions, feats = z[batch[:,None],t], a[batch[:,None],t[:,:3]], h[batch,off]
            base = parameter_matrix().detach()
            pred = head(feats)
            audit = step in (1,6,12,24,48,72)
            if audit:
                mid = pred[:,1].detach().requires_grad_()
                future_feat = read_features(x,mid,actions)
                future = head(future_feat)
                next_loss = (future-x[:,3]).square().mean()
                dm,dw,db = torch.autograd.grad(next_loss,(mid,head.weight,head.bias))
                def credit(d):
                    return torch.cat([d.T@feats[:,1], d.sum(0)[:,None]],1)
                writer = credit(dm)
                joint = writer + torch.cat([dw,db[:,None]],1)
            opt.zero_grad()
            (pred-x[:,1:]).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            opt.step()
            if audit:
                g = unit(torch.cat([head.weight.grad,head.bias.grad[:,None]],1).flatten())
                delta = parameter_matrix().detach()-base
                choose = lambda q: equal_loss_update(delta.flatten(),g,q.flatten(),feats).reshape_as(base)
                if check_solver:
                    # Times isolate solver calls. The reference already has its g and q.
                    fast = lambda: batch_update(delta,feats,pred.detach()-x[:,1:],dm)
                    ref = lambda: choose(writer)
                    timings = {"reference":[], "batch":[]}
                    funcs = {"reference":ref,"batch":fast}
                    for repeat in range(4):
                        order = ("reference","batch") if repeat%2 == 0 else ("batch","reference")
                        for key in order:
                            tick = time.perf_counter()
                            vals = funcs[key]()
                            timings[key].append(time.perf_counter()-tick)
                            if key == "reference":
                                ref_step = vals
                            else:
                                fast_step = vals
                    rel = float((fast_step-ref_step).double().norm()/ref_step.double().norm())
                    realized = outcomes(x,actions,feats,base,fast_step)["one"].mean()
                    ordinary = outcomes(x,actions,feats,base,delta)["one"].mean()
                    error = float((realized/ordinary-1).abs())
                    assert rel < 1e-4 and error < 1e-5, (task,rel,error)
                    pack["checks"].append({"seed":seed,"step":step,"rel":rel,"mse_gap":error,
                        "reference":float(np.median(timings["reference"])),"batch":float(np.median(timings["batch"]))})
                    continue
                candidates = {"adam":delta,"writer":choose(writer),"shared":choose(joint),
                              "shuffled":choose(credit(dm.roll(1,0)))}
                row = {"seed":seed,"step":step,"train":{},"test":{}}
                for name, cand in candidates.items():
                    small = outcomes(x,actions,feats,base,cand)
                    row["train"][name] = {k:float(v.mean()) for k,v in small.items()}
                    large = outcomes(tx,ta,th,base,cand)
                    row["test"][name] = {k:v.reshape(len(test_ids),3).mean(1).tolist() for k,v in large.items()}
                pack["checks"].append(row)
    check = pack["checks"]
    assert len(check)==18
    if check_solver:
        pack["summary"] = {k:float(np.median([r[k] for r in check])) for k in ("reference","batch")}
        pack["summary"].update({k:float(max(r[k] for r in check)) for k in ("rel","mse_gap")})
        (HERE/f"batch-equivalence-{task}.json").write_text(json.dumps(pack,allow_nan=False))
        print(task,pack["summary"],flush=True)
        return
    max_gap=max(abs(row["train"][k]["one"]/row["train"]["adam"]["one"]-1)
                for row in check for k in ("writer","shared","shuffled"))
    assert max_gap < 1e-5
    def compare(method, ref, outcome):
        mat = lambda key: np.array([row["test"][key][outcome] for row in check])
        return improvement(mat(method),mat(ref))
    pack["summary"] = {"max_one_gap":max_gap,"writer_only":compare("writer","adam","writer"),
                       "actual_shared":compare("writer","adam","shared"),"vs_shuffled":compare("writer","shuffled","shared"),
                       "joint_vs_writer":compare("shared","writer","shared"),"joint_vs_adam":compare("shared","adam","shared"),
                       "train_wins":sum(row["train"]["writer"]["writer"]<row["train"]["adam"]["writer"] for row in check)}
    (HERE/f"step-transfer-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,pack["summary"],flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task, "--check-solver" in sys.argv)
