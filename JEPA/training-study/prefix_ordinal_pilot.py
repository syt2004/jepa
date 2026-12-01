"""Paired short pixel training on original trajectories with and without a midpoint readout."""
import json
import sys

import numpy as np
import torch
from torch import nn

from action_offset_external import rows
from method_pilot import HERE
from protected_pixels import SIGReg, images, make_model
from task_units import error_units


def terminal(model, history, actions):
    mid = model.predict(history, actions[:, :2])[:, -1:]
    tokens = model.predictor(torch.cat((history, mid), 1), actions)[:, -1]
    hidden = model.pred_proj.net[:-1](tokens)
    return model.pred_proj.net[-1](hidden), model.bias_head(hidden)[:, 0]


def pairs(metric, local):
    a, b, _, sign = rows(np.zeros_like(metric), metric, local)
    # rows orders goals innermost and keeps ties only above its 1% threshold.
    i, j = np.triu_indices(len(metric), 1)
    gap = metric[i] - metric[j]
    keep = abs(gap) > .01 * np.ptp(metric, axis=0)
    if local:
        g = np.arange(metric.shape[1])
        keep &= (i[:, None] != g) & (j[:, None] != g)
    ix, goal = np.nonzero(keep)
    np.testing.assert_array_equal(i[ix], a)
    np.testing.assert_array_equal(j[ix], b)
    return a, b, goal, sign


@torch.no_grad()
def evaluate(model, test, indices):
    history, pre, options, frames = test
    model.eval()
    h = model.encode({'pixels': images(history)})['emb']
    n, k = frames.shape[:2]
    goals = torch.cat([model.encode({'pixels': images(v[:, None])})['emb'][:, 0]
                       for v in frames.flatten(0, 1).split(48)]).reshape(n, k, -1)
    actions = torch.cat((pre.repeat_interleave(k, 0), options.repeat(n, 1)[:, None]), 1)
    h = h.repeat_interleave(k, 0)
    parts = [terminal(model, v, model.action_encoder(a)) for v, a in zip(h.split(48), actions.split(48))]
    p = torch.cat([v[0] for v in parts]).reshape(n, k, -1).double()
    bias = torch.cat([v[1] for v in parts]).reshape(n, k).numpy()
    result = {name: [] for name in ('active', 'off', 'permuted')}
    for i in range(n):
        local = (p[i, :, None] - goals[i, None]).square().mean(-1).numpy()
        external = (p[i, :, None] - goals[np.arange(n) != i].flatten(0, 1)[None]).square().mean(-1).numpy()
        for name, offset in [('active', bias[i]), ('off', bias[i]*0), ('permuted', np.roll(bias[i], 1))]:
            counts = []
            for c, (a, b, g, sign) in zip((local, external), indices[i]):
                m = c[a, g] - c[b, g] + offset[a] - offset[b]
                counts.extend((float(((1 + np.sign(m)*sign)/2).sum()), len(sign)))
            result[name].append(counts)
    return result


def run(task, seed, steps=48):
    with np.load(HERE/f'ordinal-input-{task}.tmp.npz') as data:
        raw, u = (torch.from_numpy(data[k][:64]) for k in ('pixels', 'u'))
        train = data['ids'][:64]
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        test = tuple(torch.from_numpy(f[k]) for k in ('h', 'pre', 'u', 'goal'))
        ids, metric = f['ids'], f['physical']
    with np.load(HERE/f'native-twelve-{task}.npz') as f:
        np.testing.assert_array_equal(ids, f['ids'])
        states = f['state']
    assert set(ids).isdisjoint(train)
    indices = []
    for i in range(len(ids)):
        external = states[np.arange(len(ids)) != i].reshape(-1, states.shape[-1])
        d = error_units(task, states[i, :, None], external[None], local=True)
        indices.append((pairs(metric[i], True), pairs(d, False)))
    gen = torch.Generator().manual_seed(seed + 135)
    batches = [(torch.randperm(len(raw), generator=gen)[:16],
                torch.randint(3, (16, 1), generator=gen) + torch.arange(4)) for _ in range(steps)]
    result = {}
    for method in ('two_step', 'midpoint', 'shuffle'):
        torch.manual_seed(seed)
        model = make_model(u.shape[-1])
        model.bias_head = nn.Linear(model.pred_proj.net[-1].in_features, 1)
        nn.init.zeros_(model.bias_head.weight)
        nn.init.zeros_(model.bias_head.bias)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
        reg = SIGReg(num_proj=128)
        for j, (ii, times) in enumerate(batches):
            torch.manual_seed(seed*1009+j)
            model.train()
            z = model.encode({'pixels': images(raw[ii[:, None], times])})['emb']
            acts = model.action_encoder(u[ii[:, None], times[:, :3]])
            one = model.predict(z[:, :3], acts)
            loss = (one-z[:, 1:]).square().mean() + .09*reg(z.transpose(0, 1))
            model.pred_proj.eval()
            p, bias = terminal(model, z[:, :2], acts)
            loss = loss + (p-z[:, 3]).square().mean()
            if method != 'two_step':
                displacement = p.detach()-z[:, 0].detach()
                target = (displacement*(z[:, 3]-p).detach()).mean(-1)
                if method == 'shuffle':
                    target = target.roll(1)
                loss = loss + (bias-target).square().mean()/displacement.square().mean().clamp_min(1e-8)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        result[method] = evaluate(model, test, indices)
    path = HERE/f'prefix-short-{task}-{seed}.json'
    path.write_text(json.dumps(dict(steps=steps, seed=seed, ids=ids.tolist(), train=train.tolist(),
                                    records=result), allow_nan=False))
    print(task, seed, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for seed in map(int, sys.argv[2:]):
        run(sys.argv[1], seed)
