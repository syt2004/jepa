"""Keep the revealed command, alternate command, target sampler, and test states fixed."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from action_moment import collect
from forecast_rotation import branch
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def add_bias(x):
    return torch.cat((x, torch.ones_like(x[:, :1])), 1)


def head_features(model, h, pre):
    return add_bias(collect(model, h, model.action_encoder(pre)))


def cotangents(m, h, pre, menu, y, mid):
    true_read = branch(m, h, pre, menu, h[:, 2])
    factual, propagation = [], []
    for i in range(menu.shape[1]):
        state = mid.detach().requires_grad_()
        pred = branch(m, h, pre, menu[:, i:i+1], state)[:, 0]
        for target, out in ((y[:, i], factual), (true_read[:, i], propagation)):
            grad, = torch.autograd.grad(pred, state, 2 * (pred - target)/pred.shape[-1],
                                        retain_graph=out is factual)
            out.append(grad.detach().double())
    return torch.stack(factual, 1), torch.stack(propagation, 1)


def fit_step(features, wanted, rule):
    gram = features @ features.T
    if rule == "sgd":
        return features.T @ wanted
    if rule == "ridge":
        penalty = .1 * gram.diagonal().mean()
        return features.T @ torch.linalg.solve(gram + penalty * torch.eye(len(gram)), wanted)
    raise ValueError(rule)


def run(task):
    panel = test_sets(task, set())["shared"]
    ids, h, pre, menu, y, _ = panel
    n, k = menu.shape[:2]
    model = model_for(task, menu.shape[-1]//5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    w0 = torch.cat((head.weight.T, head.bias[None]), 0).double()
    x = head_features(model, h[:, :2], pre)
    mid = model.predict(h[:, :2], model.action_encoder(pre))[:, -1]
    torch.testing.assert_close((x @ w0).float(), mid, atol=3e-6, rtol=1e-5)
    radius = .1 * (mid-h[:, 2]).double().norm(dim=1, keepdim=True)
    g, t = cotangents(model, h, pre, menu, y, mid)
    splits = torch.randperm(n, generator=torch.Generator().manual_seed(77819)).chunk(2)
    losses = {}

    def record(label, pred, target, ix):
        v = (pred.double()-target.double()).square().mean((1, 2))
        losses.setdefault(label, torch.zeros(n, dtype=v.dtype))[ix] += v/k

    for a in range(k):
        b = (a+k//2)%k
        keep = [j for j in range(k) if j not in (a,b)]
        options, targets = menu[:, keep], y[:, keep]
        all_ix = torch.arange(n)
        base = branch(model, h, pre, options, mid)
        record("base", base, targets, all_ix)
        for mode, field in (("ordinary", g[:,a]), ("augmented", g[:,a]+.5*t[:,b])):
            wanted = -radius*F.normalize(field, dim=1)
            pred = branch(model, h, pre, options, mid+wanted.float())
            record(f"local/{mode}", pred, targets, all_ix)
            for train, test in (splits, splits[::-1]):
                for rule in ("sgd","ridge"):
                    delta = fit_step(x[train], wanted[train], rule)
                    fitted = x[train] @ delta
                    delta *= radius[train].square().sum().sqrt()/fitted.norm().clamp_min(1e-12)
                    for tag, ix in (("fit",train),("unseen",test)):
                        move = x[ix] @ delta
                        for scope in ("direction","writer","tied"):
                            if scope=="direction":
                                # Diagnostic intervention at equal per-state norm, uses test radius.
                                m1 = mid[ix] + (radius[ix]*F.normalize(move,dim=1)).float()
                            else:
                                m1 = mid[ix]+move.float()
                            if scope=="tied":
                                w1 = w0+delta
                                head.weight.copy_(w1[:-1].T)
                                head.bias.copy_(w1[-1])
                                verify = model.predict(h[ix,:2], model.action_encoder(pre[ix]))[:,-1]
                                torch.testing.assert_close(verify,m1,atol=3e-6,rtol=1e-5)
                            q = branch(model,h[ix],pre[ix],options[ix],m1)
                            if scope=="tied":
                                head.weight.copy_(w0[:-1].T)
                                head.bias.copy_(w0[-1])
                            record(f"{rule}/{tag}/{scope}/{mode}",q,targets[ix],ix)
    scores = {}
    for key in losses:
        if key.endswith("/ordinary"):
            group = key.rsplit("/",1)[0]
            baseline, aug = losses[key], losses[group+"/augmented"]
            scores[group] = ratios(100*(baseline-aug),losses["base"])
    output = {"ids":ids,"folds":[v.tolist() for v in splits],"scores":scores,
              "errors":{k:v.tolist() for k,v in losses.items()}}
    (HERE/f"repair-transfer-factorial-{task}.json").write_text(json.dumps(output,allow_nan=False))
    print(task, {k:round(v[0],3) for k,v in scores.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
