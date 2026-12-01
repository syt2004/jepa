"""Attribute the observed contrast of two logged transitions to the action axis."""
import json
import sys

import numpy as np
import torch
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from motion_train import choose


@torch.no_grad()
def run(task, projection=False, fit=False):
    parts = [panel(task, ROOT / p / task / "observations.npz") for p in ("prospective", "timing", "replication")]
    states, actions = (torch.cat([p[i] for p in parts]) for i in (0, 1))
    ids = np.concatenate([p[2] for p in parts])
    model = model_for(task, actions.shape[-1] // 5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    initial = {k: v.clone() for k, v in head.state_dict().items()}

    def features(h, a):
        out = []
        for z, u in zip(h.split(48), a.split(48)):
            tokens = model.predictor(z, u)
            v = model.pred_proj.net[:-1](tokens.flatten(0, 1))
            out.append(v.reshape(len(z), z.shape[1], -1))
        return torch.cat(out)

    x = states.unfold(1, 4, 1).transpose(2, 3).flatten(0, 1)
    u = model.action_encoder(actions).unfold(1, 3, 1).transpose(2, 3).flatten(0, 1)
    assert len(x) == len(u) == 3 * len(ids) and len(set(ids)) == len(ids)
    clean = features(x[:, :3], u)
    shared = head(features(x[:, :2], u[:, :2])[:, -1])
    h = torch.cat([x[:, :2], shared[:, None]], 1)
    logged = features(h, u)[:, -1]
    # Pair based solely on the recorded history accessible before the two commands.
    distances = torch.cdist(x[:, :3].flatten(1), x[:, :3].flatten(1))
    episode = torch.arange(len(x)) // 3
    distances.masked_fill_(episode[:, None] == episode[None], torch.inf)
    mate = distances.argmin(1)
    swapped = features(h, torch.cat([u[:, :2], u[mate, 2:3]], 1))[:, -1]
    back = features(h[mate], torch.cat([u[mate, :2], u[:, 2:3]], 1))[:, -1]
    diag = logged[mate] - logged
    action = .5 * (swapped - logged + logged[mate] - back)
    context = .5 * (back - logged + logged[mate] - swapped)
    torch.testing.assert_close(diag, action + context, atol=3e-6, rtol=1e-5)
    truth = x[mate, 3] - x[:, 3]
    if projection or fit:
        clean_log = clean[:, -1]
        clean_swap = features(x[:, :3], torch.cat([u[:, :2], u[mate, 2:3]], 1))[:, -1]
        clean_back = features(x[mate, :3], torch.cat([u[mate, :2], u[:, 2:3]], 1))[:, -1]
        clean_action = .5 * (clean_swap - clean_log + clean_log[mate] - clean_back)

    probes = {}
    for label, filename in (("branches", "choice-branches"), ("replication", "segment-validation-branches")):
        src = HERE / f"{filename}-{task}.npz"
        if src.exists():
            with np.load(src) as f:
                probes[label] = dict(f)
            assert not set(probes[label]["ids"]) & set(ids)
    if len(probes) > 1:
        assert not set(probes["branches"]["ids"]) & set(probes["replication"]["ids"])

    def measure(data):
        pre, y, prefix, commands = [torch.from_numpy(data[k]) for k in ("pre", "end", "prefix", "branches")]
        n, k = y.shape[:2]
        a = model.action_encoder(prefix)
        b = model.action_encoder(commands)
        mid = head(features(pre[:, :2], a)[:, -1])
        hist = torch.cat([pre[:, :2], mid[:, None]], 1).repeat_interleave(k, 0)
        ac = torch.cat([a[:, None].expand(n, k, 2, -1), b[:, :, None]], 2).flatten(0, 1)
        pred = head(features(hist, ac)[:, -1]).reshape_as(y).double()
        err = pred - y
        centered = err - err.mean(1, keepdim=True)
        cost = (pred[:, :, None] - y[:, None]).square().mean(-1).numpy()
        got, best = choose(cost, data["dist"], True)
        return {"effect": centered.square().sum((1, 2)).tolist(), "regret": (got - best).mean(1).tolist()}

    if fit:
        # Can one shared head learn the local corrections, even when optimized for them directly?
        # Validation uses new episodes on both sides of each pair. Never select a scale on simulator outcomes.
        residual = truth - diag @ head.weight.T
        teacher = (clean_action - action) @ head.weight.T
        g = torch.Generator().manual_seed(57203)
        is_train = torch.zeros(len(ids), dtype=torch.bool)
        is_train[torch.randperm(len(ids), generator=g)[:len(ids)*2//3]] = True
        tr = is_train[episode] & is_train[episode[mate]]
        va = ~is_train[episode] & ~is_train[episode[mate]]
        assert tr.sum() > 20 and va.sum() > 8
        delta = action.double()
        def ridge(features, target, strength):
            gram = features @ features.T
            scale = gram.diagonal().median().clamp_min(1e-16)
            dual = torch.linalg.solve(gram + torch.eye(len(gram), dtype=gram.dtype)*strength*scale, target)
            return dual.T @ features
        rows = {"native": {k: measure(d) for k, d in probes.items()}}
        fit_stats = {}
        for mode in ("project", "matched_teacher", "wrong"):
            target = projected(residual, teacher, mode).double()
            train_target = projected(residual[tr], teacher[tr], mode).double()
            val_target = projected(residual[va], teacher[va], mode).double()
            scales = (.01,.1,1.,10.,100.)
            costs = []
            for value in scales:
                change = ridge(delta[tr], train_target, value)
                costs.append(float((delta[va] @ change.T - val_target).square().sum()))
            best = int(np.argmin(costs))
            fit_stats[mode] = {"lambda":scales[best], "n_train":int(tr.sum()), "n_val":int(va.sum()),
                               "validation_R2_zero":1-min(costs)/float(val_target.square().sum())}
            change = ridge(delta, target, scales[best])
            head.load_state_dict(initial)
            head.weight.add_(change.to(head.weight))
            rows[mode] = {k: measure(d) for k, d in probes.items()}
        # Scalar calibration tests whether all pairs need only a change in output amplitude.
        head.load_state_dict(initial)
        response = delta @ head.weight.double().T
        target = projected(residual, teacher, "project").double()
        gain = float((target * response).sum() / response.square().sum().clamp_min(1e-12))
        center = head.weight @ logged.mean(0)
        head.weight.mul_(1+gain)
        head.bias.sub_(gain*center)
        rows["scalar"] = {k:measure(d) for k,d in probes.items()}
        fit_stats["scalar_gain"] = gain
        pack = {"train":ids.tolist(), "test":{k:d["ids"].tolist() for k,d in probes.items()},"arms":rows,"fit":fit_stats}
        (HERE / f"crossed-fit-{task}.json").write_text(json.dumps(pack,allow_nan=False))
        return
    results = {}
    for seed in SEEDS:
        gen = torch.Generator().manual_seed(seed + 315)
        batches = torch.randint(len(x), (48, 8), generator=gen)
        modes = ("two", "project", "teacher", "matched_teacher", "wrong", "raw") if projection else ("two", "diagonal", "action", "mispaired", "context")
        for mode in modes:
            head.load_state_dict(initial)
            head.requires_grad_(True)
            optimizer = torch.optim.AdamW(head.parameters(), lr=5e-5, weight_decay=.001)
            for i in batches:
                j = torch.cat([i, mate[i]])
                with torch.enable_grad():
                    pred = head(logged[j])
                    factual = (pred - x[j, 3]).square().mean()
                    loss = (head(clean[j]) - x[j, 1:]).square().mean() + factual
                    if projection and mode != "two":
                        with torch.no_grad():
                            observed = truth[i] - (pred[len(i):] - pred[:len(i)])
                            teacher = (clean_action[i] - action[i]) @ head.weight.T
                            correction = projected(observed, teacher, mode)
                        current = action[i] @ head.weight.T
                        loss = loss + (current - (current.detach() + correction)).square().mean()
                    elif mode != "two":
                        direction = {"diagonal": diag, "action": action, "context": context, "mispaired": action}[mode][i]
                        residual = (pred[len(i):] - pred[:len(i)] - truth[i]).detach()
                        if mode == "mispaired":
                            residual = residual.roll(1, 0)
                        # Match the auxiliary head-weight gradient norm to the factual head-weight gradient.
                        grad = 2 * residual.T @ direction / residual.numel()
                        reference = 2 * (pred.detach() - x[j, 3]).T @ logged[j] / pred.numel()
                        grad = grad * (reference.norm() / grad.norm().clamp_min(1e-12))
                        loss = loss + (head.weight * grad).sum()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
            head.requires_grad_(False)
            results.setdefault(mode, {})[str(seed)] = {label: measure(d) for label, d in probes.items()}
    pack = {"train": ids.tolist(), "test": {k: d["ids"].tolist() for k, d in probes.items()}, "arms": results}
    prefix = "crossed-project" if projection else "crossed-logs"
    (HERE / f"{prefix}-{task}.json").write_text(json.dumps(pack, allow_nan=False))
    print(task, flush=True)


def projected(observed, teacher, mode):
    unit = torch.nn.functional.normalize(observed, dim=-1, eps=1e-12)
    length = (teacher * unit).sum(-1, keepdim=True).clamp_min(0)
    if mode == "teacher":
        return teacher
    if mode == "matched_teacher":
        return torch.nn.functional.normalize(teacher, dim=-1, eps=1e-12) * length
    if mode == "wrong":
        return unit.roll(1, 0) * length
    if mode == "raw":
        return observed
    return unit * length


def pixel_loss(predict, x, act, mode):
    """Two factual steps plus an action contrast on four disjoint within-batch pairs."""
    n = len(x)
    with torch.no_grad():
        distances = torch.cdist(x[:, :3].flatten(1), x[:, :3].flatten(1))
        distances.fill_diagonal_(torch.inf)
        pairs = []
        for _ in range(n // 2):
            i, j = divmod(int(distances.argmin()), n)
            pairs.append((i, j))
            distances[[i, j]] = torch.inf
            distances[:, [i, j]] = torch.inf
        left, right = torch.tensor(pairs, device=x.device).T
        mate = torch.empty(n, dtype=torch.long, device=x.device)
        mate[left], mate[right] = right, left
    commands = torch.stack([act, torch.cat([act[:, :2], act[mate, 2:3]], 1)], 1).flatten(0, 1)
    def fork(mid):
        h = torch.cat([x[:, :2], mid[:, None]], 1).repeat_interleave(2, 0)
        p, q = predict(h, commands)[:, -1].reshape(n, 2, -1).unbind(1)
        return p, .5 * (q[left] - p[left] + p[right] - q[right])
    forecast, action = fork(predict(x[:, :2], act[:, :2])[:, -1])
    factual = (forecast - x[:, 3]).square().mean()
    if mode == "two":
        return factual
    with torch.no_grad():
        _, clean = fork(x[:, 2])
        residual = x[:, 3] - forecast
        target = action.detach() + projected(residual[right] - residual[left], clean - action, mode)
    return factual + (action - target).square().mean()


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in (arg for arg in sys.argv[1:] if not arg.startswith("--")):
        run(task, "--project" in sys.argv, "--fit" in sys.argv)
