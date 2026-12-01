"""Does the downstream value of one equal-length factual repair transfer to new actions and starts?"""
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from action_moment import collect
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics
from action_plane_summary import summarize as accuracy
from action_gradient_transfer import summarize as reduction


def batches(model, hist, previous, commands, target, radius):
    feature = collect(model, hist[:, :2], model.action_encoder(previous)).float()
    middle = model.pred_proj.net[-1](feature)
    direction = normalize(hist[:, 2] - middle, dim=-1)
    starts, choices, dim = target.shape
    controls = torch.cat((previous.repeat_interleave(choices, 0),
                          commands.reshape(-1, 1, commands.shape[-1])), 1)
    encoded = model.action_encoder(controls)

    def read(p):
        context = torch.cat((hist[:, :2], p[:, None]), 1).repeat_interleave(choices, 0)
        return model.pred_proj.net[-1](collect(model, context, encoded).float()).reshape(starts, choices, dim)

    native = read(middle)
    moved = read(middle + radius * direction)
    squared = (native - target).square().mean(-1)
    gain = squared - (moved - target).square().mean(-1)
    motion = (native - moved).square().mean(-1)
    return feature, middle, direction, squared, gain, motion


def opposite_pairs(size, order, scores):
    # Adjacent samples of similar middle-error magnitude compete for the same update.
    pairs = order[:2 * (size // 2)].reshape(-1, 2)
    rows = torch.arange(len(pairs))
    return pairs[rows, scores[pairs].argmax(1)], pairs[rows, scores[pairs].argmin(1)]


def ridge_predict(x, y, query):
    x, query, y = x.double(), query.double(), y.double()
    offset = x.mean(0)
    x, query = x - offset, query - offset
    gram = x @ x.T
    gram.diagonal().add_(.1 * gram.diagonal().mean().clone().clamp_min(1e-10))
    return query @ x.T @ torch.linalg.solve(gram, y - y.mean()) + y.mean()


def midranks(x):
    _, inverse, counts = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0) - (counts + 1) / 2)[inverse].numpy()


@torch.no_grad()
def run(task):
    parts = [panel(task, ROOT / folder / task / "observations.npz")
             for folder in ("prospective", "timing", "replication")]
    logs, actions = [torch.cat([part[j] for part in parts]) for j in (0, 1)]
    ids = np.concatenate([part[2] for part in parts])
    assert len(set(ids)) == len(ids)
    model = model_for(task, actions.shape[-1] // 5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    original = head.weight.clone()
    p = model.predict(logs[:, :2], model.action_encoder(actions[:, :2]))[:, -1]
    radius = .1 * (logs[:, 2] - p).norm(dim=-1).median()
    train = batches(model, logs[:, :3], actions[:, :2], actions[:, 2:3], logs[:, 3:4], radius)
    feature, middle, direction, endpoint_error, gain, motion = train
    middle_error = (logs[:, 2] - middle).norm(dim=-1)
    panels = test_sets(task, set(ids))
    result = {"radius": float(radius), "train_ids": ids.tolist(), "panels": {}}
    for tag, (held, h, prev, cmds, y, physical) in panels.items():
        assert set(held).isdisjoint(ids)
        f, mid, _, err, gain_test, shift = batches(model, h, prev, cmds, y, radius)
        others = gain_test[:, 1:].mean(1)
        estimate = ridge_predict(feature, gain[:, 0], f)
        signals = {"recorded_gain": gain_test[:, 0], "past_only": estimate,
                   "middle_error": (h[:, 2] - mid).norm(dim=-1), "recorded_error": err[:, 0],
                   "output_shift": shift[:, 0]}
        tests = {}
        for name, scores in signals.items():
            high, low = opposite_pairs(len(held), signals["middle_error"].argsort(), scores)
            if name == "middle_error":
                assert (signals[name][high] >= signals[name][low]).all()
            tests[name] = {"spearman": float(np.corrcoef(midranks(scores), midranks(others))[0,1]),
                           "pairs": len(high), "wins": int((others[high] > others[low]).sum()),
                           "high_low": float((others[high] - others[low]).mean()),
                           "advantage_over_low_pct_all_held_error": float(
                               100 * (others[high] - others[low]).mean() / err[:, 1:].mean())}
        def score():
            current = model.predict(h[:, :2], model.action_encoder(prev))[:, -1]
            n, k, _ = y.shape
            hist = torch.cat((h[:, :2], current[:, None]), 1).repeat_interleave(k, 0)
            raw = torch.cat((prev.repeat_interleave(k, 0), cmds.flatten(0, 1)[:, None]), 1)
            out = head(collect(model, hist, model.action_encoder(raw)).float()).reshape_as(y)
            costs = (out[:, :, None].double() - y[:, None].double()).square().mean(-1).numpy()
            return (out-y).double().square().mean((1, 2)), pair_metrics(costs, physical)
        values = {}
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed)
            subset = torch.randperm(len(ids), generator=generator)[:80]
            order = subset[middle_error[subset].argsort()]
            arms = {"gain": gain[:, 0], "random": torch.rand(len(ids), generator=generator),
                    "endpoint_error": endpoint_error[:, 0], "shift": motion[:, 0],
                    "middle_error": middle_error}
            for name, priority in arms.items():
                top, low = opposite_pairs(len(order), order, priority)
                for mode, selected in [(name, top)] + ([("low_gain",low)] if name=="gain" else []):
                    step = direction[selected].T @ feature[selected]
                    head.weight.copy_(original + .003 * original.norm() * step / step.norm())
                    values.setdefault(mode, []).append(score())
                    head.weight.copy_(original)
            # Full sharing of the same norm budget. Matched two-step reference updates both uses of the head.
            avg_step = direction[order].T @ feature[order]
            with torch.enable_grad():
                head.weight.requires_grad_(True)
                predicted = head(feature[order])
                context = torch.cat((logs[order, :2], predicted[:, None]), 1)
                terminal = model.predict(context, model.action_encoder(actions[order, :3]))[:, -1]
                loss = (predicted - logs[order, 2]).square().mean() + (terminal - logs[order, 3]).square().mean()
                grad, = torch.autograd.grad(loss, head.weight)
                head.weight.requires_grad_(False)
            for name, step in (("uniform", avg_step), ("two_step", -grad)):
                head.weight.copy_(original + .003 * original.norm() * step / step.norm())
                values.setdefault(name, []).append(score())
                head.weight.copy_(original)
        ranks = {k:[v[1] for v in series] for k,series in values.items()}
        mse = {k:torch.stack([v[0] for v in series]).mean(0) for k,series in values.items()}
        result["panels"][tag] = {"held": held, "diagnosis": tests, "gain_vs":
                                 {k:{"physical":accuracy(ranks,k)["gain"],"mse":reduction(mse[k]-mse["gain"],mse[k])}
                                  for k in mse if k!="gain"}}
    (HERE / f"repair-budget-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task, result["panels"]["natural"]["diagnosis"],flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task_name in sys.argv[1:]:
        run(task_name)
