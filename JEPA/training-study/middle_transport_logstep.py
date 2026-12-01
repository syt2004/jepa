"""Single matched-norm weight update from ordinary action logs, then native two-step rollouts."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import branch, training_data
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def step(model, x, u, mode):
    head = model.pred_proj.net[-1]
    head.requires_grad_(True)
    ac = model.action_encoder(u)
    mid = model.predict(x[:, :2], ac[:, :2])[:, -1]
    pre, command = u[:, :2], u[:, 2:3]
    q = branch(model, x, pre, command, mid)[:, 0]
    base = (q - x[:, 3]).square().mean()
    if mode != "ordinary":
        other = command.roll(1, 0)
        qb = branch(model, x, pre, other, mid)[:, 0]
        with torch.no_grad():
            ya = branch(model, x, pre, command, x[:, 2])[:, 0]
            yb = branch(model, x, pre, other, x[:, 2])[:, 0]
        proxy = (qb-yb).square().mean()
        if mode in ("exchange", "reverse"):
            proxy = proxy - (q-ya).square().mean()
        elif mode == "same_command":
            proxy = (q-ya).square().mean()
        delta, = torch.autograd.grad(proxy, mid, retain_graph=True)
        if mode == "wrong_state":
            delta = delta.roll(1, 0)
        sign = -1 if mode == "reverse" else 1
        base = base + sign * 0.5 * ((mid - mid.detach()) * delta.detach()).sum()
    grads = torch.autograd.grad(base, (head.weight, head.bias))
    head.requires_grad_(False)
    return grads


def run(task):
    panel = test_sets(task, set())["shared"]
    ids, z, u = training_data(task, panel[0])
    m = model_for(task, u.shape[-1] // 5).eval().requires_grad_(False)
    head = m.pred_proj.net[-1]
    orig = [p.detach().clone() for p in (head.weight, head.bias)]
    radius = .001 * orig[0].norm()
    _, h, pre, menu, y, _ = panel
    def assess():
        mid = m.predict(h[:, :2], m.action_encoder(pre))[:, -1]
        return (branch(m, h, pre, menu, mid).double()-y).square().mean((1, 2)).numpy()
    native = assess()
    loss = {}
    seeds = [523, 1537, 3929, 6151]
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        ix = torch.randperm(len(z), generator=gen)[:64]
        t = torch.randint(3, (len(ix), 1), generator=gen) + torch.arange(4)
        x, a = z[ix[:, None], t], u[ix[:, None], t[:, :3]]
        for mode in ("ordinary", "exchange", "reverse", "additional", "same_command", "wrong_state"):
            grad = step(m, x, a, mode)
            scale = radius / sum(g.square().sum() for g in grad).sqrt()
            for p, v, g in zip((head.weight, head.bias), orig, grad):
                p.copy_(v-scale*g)
            loss.setdefault(mode, []).append(assess())
            for p, v in zip((head.weight, head.bias), orig):
                p.copy_(v)
    mean = {k: np.mean(v, 0) for k, v in loss.items()}
    contrasts = {k: ratios(100*(v-mean["exchange"]), native) for k,v in mean.items() if k != "exchange"}
    out = {"pool": ids.tolist(), "test": panel[0], "seeds": seeds, "relative_weight_step": .001,
           "gain_vs": contrasts, "per_seed_gain_vs_ordinary": (100*(np.mean(loss["ordinary"],1)
               -np.mean(loss["exchange"],1))/native.mean()).tolist(),
           "ordinary_gain": ratios(100*(native-mean["ordinary"]),native),
           "additional_gain_vs": {k: ratios(100*(v-mean["additional"]),native)
                                  for k,v in mean.items() if k != "additional"}}
    (HERE/f"middle-transport-logstep-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task, contrasts["ordinary"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
