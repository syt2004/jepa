"""Compare ordinary and action-centered one-step updates on identical logged windows."""
import json
import sys

import numpy as np
import torch

from action_calibration_paths import apply_map, held, rotation
from forecast_rotation import training_data
from method_pilot import HERE, model_for
from protected_response import physical


def predict(model, history, prefix, commands, matrix):
    last = model.action_encoder(apply_map(commands[:, None], matrix))
    return model.predict(history, torch.cat((prefix, last), 1))[:, -1]


@torch.no_grad()
def scores(model, bank, matrix):
    ids, history, old, options, target, _, _, _ = bank
    n, k = options.shape[:2]
    pred = predict(model, history[:, 1:].repeat_interleave(k, 0),
                   model.action_encoder(old[:, -1:]).repeat_interleave(k, 0),
                   options.flatten(0, 1), matrix).reshape_as(target)
    residual = (pred - target).double()
    contrast = residual - residual.mean(1, keepdim=True)
    downstream = held(model, bank, matrix)
    return dict(contrast=contrast.square().mean((1, 2)).tolist(),
                middle=residual.square().mean((1, 2)).tolist(),
                end=downstream['end']['mse'], physical=downstream['physical'],
                map_error=float((matrix - torch.eye(len(matrix))).square().sum()))


def run(task):
    ids, z, u = training_data(task, set())
    bank = physical(task, set(ids))
    d = u.shape[-1] // 5
    model = model_for(task, d).eval().requires_grad_(False)
    enc = model.action_encoder(u)
    seeds = [523, 1537, 3929, 6151, 8191, 12007]
    out = dict(train=ids.tolist(), test=bank[0], seeds=seeds, rows={})
    for degrees in (0, 30):
        q = rotation(d, degrees)
        rows = {'before': [scores(model, bank, q)]}
        for seed in seeds:
            rng = torch.Generator().manual_seed(seed)
            batches = [(torch.randperm(len(ids), generator=rng)[:16],
                        torch.randint(3, (16,), generator=rng)) for _ in range(24)]
            for arm in ('ordinary', 'center', 'foreign_history'):
                correction = torch.eye(d).requires_grad_()
                opt = torch.optim.Adam([correction], lr=.015)
                for ix, t in batches:
                    h = z[ix[:, None], t[:, None] + torch.arange(2)]
                    old = enc[ix, t][:, None]
                    action = u[ix, t+1]
                    factual = predict(model, h, old, action, q @ correction)
                    signal = factual - z[ix, t+2]
                    if arm != 'ordinary':
                        # Same donor action in both controls. Only the conditioning history changes.
                        hp, op = (h, old) if arm == 'center' else (h.roll(1, 0), old.roll(1, 0))
                        probe = predict(model, hp, op, action.roll(1, 0), q @ correction)
                        signal = signal - (probe - probe.detach())
                    opt.zero_grad()
                    signal.square().mean().backward()
                    opt.step()
                rows.setdefault(arm, []).append(scores(model, bank, (q @ correction).detach()))
        out['rows'][degrees] = rows
        print(task, degrees, {a:round(float(np.mean([v['contrast'] for v in vs])),6)
                              for a,vs in rows.items()}, flush=True)
    (HERE / f'action-tangent-center-{task}.json').write_text(json.dumps(out, allow_nan=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
