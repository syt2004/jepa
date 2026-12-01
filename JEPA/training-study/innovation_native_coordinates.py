"""Same causal-coordinate comparison on frozen, deployed LeWM encoder outputs."""
import json
import sys

import numpy as np
import torch
from torch import nn

from innovation_coordinates import InnovationPredictor
from method_pilot import HERE, ROOT, SEEDS, panel
from protected_pixels import ARPredictor, Embedder, MLP
from trace_offset import test_sets
from witness_switch import pair_metrics


def make_native(dim, adim, mode):
    network = ARPredictor(num_frames=3, depth=2, heads=3, dim_head=16, mlp_dim=192,
                          input_dim=dim, hidden_dim=48, output_dim=48)
    head = MLP(48, 192, dim, norm_fn=nn.LayerNorm)
    nn.init.zeros_(head.net[-1].weight)
    nn.init.zeros_(head.net[-1].bias)
    m = InnovationPredictor(nn.Identity(), network, Embedder(input_dim=adim, emb_dim=dim),
                            nn.Identity(), head)
    m.coordinate = mode
    return m


@torch.no_grad()
def evaluate(m, bank):
    ids, states, prefix, options, targets, distance = bank
    n, k = options.shape[:2]
    a = m.action_encoder(torch.cat((prefix.repeat_interleave(k, 0), options.flatten(0, 1)[:, None]), 1))
    mid = m.predict(states[:, :2], m.action_encoder(prefix))[:, -1:]
    def read(value, observed):
        h = torch.cat((states[:, :2], value), 1).repeat_interleave(k, 0)
        return m.predict(h, a, [True, True, observed])[:, -1].reshape_as(targets)
    out = {'ids': ids}
    results = [('rollout', read(mid, False)), ('observed', read(states[:, 2:3], True)),
               ('suppress_observed', read(states[:, 2:3], False))]
    if m.coordinate == 'history_innovation':
        out['actual_motion_energy'] = (states[:,2]-states[:,1]).square().mean(-1).tolist()
        out['forecast_motion_energy'] = (mid[:,0]-states[:,1]).square().mean(-1).tolist()
        m.coordinate = 'history_difference'
        # Keep the writer, inputs, and learned weights fixed. Replace the
        # reader's reference for every genuinely observed history transition.
        results.append(('same_weights_difference', read(mid, False)))
        m.coordinate = 'history_innovation'
    for name, pred in results:
        cost = (pred.double()[:, :, None]-targets.double()[:, None]).square().mean(-1).numpy()
        out[name] = pair_metrics(cost, distance)
        error = pred-targets
        out[name]['branch_error'] = (error-error.mean(1, keepdim=True)).square().mean((1, 2)).tolist()
    return out


def run(task, modes=('innovation', 'raw', 'difference')):
    splits = [panel(task, ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z, u = [torch.cat([v[i] for v in splits]) for i in (0, 1)]
    ids = np.concatenate([v[2] for v in splits])
    assert len(ids) == len(set(ids))
    banks = test_sets(task, set(ids))
    for seed in SEEDS:
        gen = torch.Generator().manual_seed(seed+1301)
        batches = [(torch.randperm(len(z), generator=gen)[:16],
                    torch.randint(3, (16, 1), generator=gen)+torch.arange(4)) for _ in range(128)]
        for mode in modes:
            torch.manual_seed(seed)
            model = make_native(z.shape[-1], u.shape[-1], mode)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
            for ix, t in batches:
                x = z[ix[:, None], t]
                a = model.action_encoder(u[ix[:, None], t[:, :3]])
                teacher = model.predict(x[:, :3], a)
                mid = teacher[:, 1:2]
                q = model.predict(torch.cat((x[:, :2], mid), 1), a, [True, True, False])[:, -1]
                loss = (teacher-x[:, 1:]).square().mean()+(q-x[:, 3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            model.eval()
            stats = {name: evaluate(model, bank) for name, bank in banks.items()}
            out = dict(task=task, seed=seed, train=ids.tolist(), mode=mode, steps=len(batches), panels=stats)
            (HERE/f'innovation-native-{task}-{seed}-{mode}.json').write_text(json.dumps(out, allow_nan=False))
        print(task, seed, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    modes = ('innovation','raw','difference')
    if '--history' in sys.argv:
        modes = ('history_innovation', 'history_difference')
    if '--stop' in sys.argv:
        modes = ('history_stop',)
    if '--diagnostics' in sys.argv:
        modes = ('history_innovation',)
    for task in [t for t in sys.argv[1:] if t not in ('--history','--stop','--diagnostics')]:
        run(task, modes)
