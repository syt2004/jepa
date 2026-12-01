"""Test a single output-head update that makes an endpoint prefer the observed better repair."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from forecast_rotation import branch, training_data
from goal_log_odds import rollout
from matched_repair_choice import repair_pair
from method_pilot import HERE, SEEDS, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


def probes(model, history, pre, acts):
    mid, _, pair = repair_pair(model, history, pre)
    p, q = (branch(model, history, pre, acts, side.float()).double() for side in pair)
    axis = torch.nn.functional.normalize(q - p, dim=-1)
    return mid, (p + q) / 2, axis


def signed(x, center, axis):
    return ((x - center) * axis).sum(-1, keepdim=True)


def adjustment(p, y, center, axis):
    margin = signed(p, center, axis)
    wrong = margin * signed(y, center, axis) < 0
    return -margin * wrong * axis


@torch.no_grad()
def run(task):
    ids, z, u = training_data(task, set())
    panels = test_sets(task, set())
    assert all(set(ids).isdisjoint(row[0]) for row in panels.values())
    model = model_for(task, u.shape[-1] // 5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    w0, b0 = head.weight.clone(), head.bias.clone()
    turns = []
    for t in range(3):
        h, pre, act = z[:, t:t+3], u[:, t:t+2], u[:, t+2:t+3]
        mid, center, axis = probes(model, h, pre, act)
        x = collect(model, torch.cat([h[:, :2], mid[:, None]], 1), model.action_encoder(u[:, t:t+3]))
        pred = head(x.float()).double()
        turns.append((x, pred, z[:, t+3].double(), center[:, 0], axis[:, 0]))
    X, P, Y, C, V = [torch.stack(values, dim=1) for values in zip(*turns)]
    held = {}
    for name, (_, h, pre, acts, y, physical) in panels.items():
        _, c, v = probes(model, h, pre, acts)
        held[name] = c, v
    votes = {k:{} for k in held}
    plans = {k:{} for k in held}
    logs = []
    for seed in SEEDS:
        ix = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))[:80]
        x, p, y, c, v = [a[ix].flatten(0, 1) for a in (X, P, Y, C, V)]
        aug = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
        direct = y - p
        grad = direct.T @ aug / len(x)
        scale = .1 * direct.norm() / (aug @ grad.T).norm()
        base = scale * grad
        row = {}
        for mode in ('ordinary', 'vote', 'shuffled'):
            axis = v if mode == 'vote' else v.roll(3, dims=0)
            delta = adjustment(p, y, c, axis)
            step = grad if mode == 'ordinary' else delta.T @ aug / len(x)
            row[mode] = float(delta.norm() / direct.norm())
            update = step * (base.norm() / step.norm())
            head.weight.copy_(w0 + update[:, :-1].to(w0))
            head.bias.copy_(b0 + update[:, -1].to(b0))
            for name, (_, h, pre, acts, goals, physical) in panels.items():
                yp = rollout(model, h, pre, acts).double()
                c_test, v_test = held[name]
                mask = signed(yp, c_test, v_test) * signed(goals.double(), c_test, v_test) > 0
                votes[name].setdefault(mode, []).append(mask.double().mean((1,2)).numpy())
                costs = (yp[:,:,None] - goals[:,None].double()).square().mean(-1)
                plans[name].setdefault(mode, []).append(pair_metrics(costs.numpy(), physical))
        logs.append(row)
    out = {'train_ids': ids.tolist(), 'seeds': list(SEEDS), 'signal_norm': logs, 'panels': {}}
    for name, rows in votes.items():
        avg = {k:np.mean(v, axis=0) for k,v in rows.items()}
        out['panels'][name] = {'ids': panels[name][0], 'physical_vs_ordinary': summarize(plans[name], 'ordinary'),
            'physical_vs_shuffled': summarize(plans[name], 'shuffled')['vote'],
            'vote_accuracy': {k:float(a.mean()) for k,a in avg.items()},
            'vote_difference': {k:ratios(100 * (avg['vote'] - avg[k]), np.ones_like(avg[k])) for k in ('ordinary','shuffled')}}
    (HERE / f'repair-vote-step-{task}.json').write_text(json.dumps(out, allow_nan=False))
    print(task, out['panels']['shared']['physical_vs_ordinary']['vote'], out['panels']['shared']['vote_difference'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
