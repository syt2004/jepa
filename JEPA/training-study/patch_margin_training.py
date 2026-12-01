"""Paired, frozen-encoder pilot on logged trajectories. No physical labels enter training."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, ROOT, SEEDS, model_for
from patch_origin_choices import Retile, VIEWS
from trace_offset import test_sets
from action_plane_summary import summarize
from goal_log_odds import rollout
from witness_switch import pair_metrics


def prepare(task):
    from data import read
    tests = test_sets(task, set())
    exclude = set().union(*(row[0] for row in tests.values()))
    with np.load(HERE / f'tick-pixels-{task}.npz') as f:
        exclude.update(f['ids'])
    if task == 'reacher':
        with np.load(HERE / 'reacher-appearance-field.npz') as f:
            exclude.update(f['fit'])
    rng = np.random.default_rng(529401)
    if task == 'pusht':
        with np.load(HERE / 'logged-forks-raw-pusht.npz') as f:
            groups = f['groups']
            take = rng.choice(np.flatnonzero(~np.isin(groups, list(exclude))), 48, replace=False)
            raw, u, ids = f['frames'][take, 0], f['actions'][take, 0], groups[take]
    else:
        def select(lengths):
            return rng.choice(np.setdiff1d(np.flatnonzero(lengths >= 26), list(exclude)), 48, replace=False)
        raw, actions, _, _, ids, _, _ = read(task, episode_selector=select, episode_limit=256, anchor_frames=True)
        with np.load(ROOT / 'prospective' / task / 'observations.npz') as f:
            u = ((actions - f['mean']) / f['sd']).astype('float32').reshape(48, 5, -1)
    assert len(set(ids)) == 48 and not set(ids) & exclude
    tile = Retile(model_for(task, u.shape[-1] // 5).requires_grad_(False).eval())
    flat = raw.reshape(-1, *raw.shape[-3:])
    z = []
    for view in ('native', 'x7'):
        chunks = [tile.encode(flat[t:t+12], *VIEWS[view]) for t in range(0, len(flat), 12)]
        z.append(torch.cat(chunks).reshape(48, 6, -1).numpy())
    np.savez_compressed(HERE / f'patch-margin-logs-{task}.npz', ids=ids, z=np.stack(z), u=u)


def distortion(p, y):
    # Each of the three timestamps serves once as a third-party goal.
    def gaps(x):
        return ((x.roll(1, -2) - y).square() - (x.roll(-1, -2) - y).square()).mean(-1)
    return gaps(p) - gaps(y)


@torch.no_grad()
def score(m, panels):
    out = {}
    for tag, (h, a, cmd, y, phys) in panels.items():
        p = rollout(m, h, a, cmd)
        c = (p[:, :, None] - y[:, None]).square().mean(-1).numpy()
        out[tag] = pair_metrics(c, phys)
        out[tag]['latent_mse'] = float((p - y).square().mean())
    return out


def run(task):
    path = HERE / f'patch-margin-logs-{task}.npz'
    if not path.exists():
        prepare(task)
    with np.load(path) as f:
        ids, z, u = f['ids'], torch.from_numpy(f['z']), torch.from_numpy(f['u'])
    tests = test_sets(task, set(ids))
    panels = {k: x[1:] for k, x in tests.items()}
    with np.load(HERE / f'patch-origin-emb-{task}.npz') as f:
        np.testing.assert_array_equal(f['ids'], tests['natural'][0])
        for j, v in enumerate(f['views']):
            if v in ('x7', 'y7'):
                phases = torch.from_numpy(f['encoded'][:, j])
                _, a, cmd, _, phys = panels['natural']
                panels[v] = (phases[:, :3], a, cmd, phases[:, 3:], phys)
    m = model_for(task, u.shape[-1] // 5).requires_grad_(False).eval()
    head = m.pred_proj.net[-1]
    initial = {k: v.detach().clone() for k, v in head.state_dict().items()}
    actions = m.action_encoder(u).detach()
    output = {'ids': ids.tolist(), 'test_ids': {k: v[0] for k,v in tests.items()}, 'steps':24,
              'original':score(m, panels), 'seed':{}}
    head.requires_grad_(True)
    for seed in SEEDS:
        gen = torch.Generator().manual_seed(seed)
        pool = torch.randperm(len(ids), generator=gen)[:32]
        batches = [(pool[torch.randperm(len(pool), generator=gen)[:8]], torch.randint(3, (8,), generator=gen)) for _ in range(24)]
        row = {'fit':ids[pool].tolist(), 'arms':{}}
        for mode in ('native', 'augment', 'separate', 'common', 'shuffle'):
            head.load_state_dict(initial)
            opt = torch.optim.AdamW(head.parameters(), lr=5e-5, weight_decay=.001)
            for ix, t in batches:
                t = t[:,None] + torch.arange(4)
                x = z[:, ix[:,None], t]
                if mode == 'native':
                    x = x[:1].expand_as(x)
                y = x[:,:,1:]
                context = x.flatten(0,1)
                a = actions[ix[:,None],t[:,:3]].repeat(2,1,1)
                teacher = m.predict(context[:,:3], a)
                mid = teacher[:,1:2]
                end = m.predict(torch.cat((context[:,:2], mid),1), a)[:,-1:]
                pred = torch.cat((teacher[:,:2], end),1).reshape_as(y)
                base = (teacher.reshape_as(y)-y).square().mean() + (pred[:,:,2]-y[:,:,2]).square().mean()
                if mode in ('common','separate','shuffle'):
                    e = distortion(pred, y)
                    if mode == 'shuffle':
                        e = torch.stack((e[0], e[1].roll(1,0)))
                    aux = e.square().mean() if mode == 'separate' else e.mean(0).square().mean()
                    # Match the force on predictions across auxiliary losses before backpropagation.
                    g, = torch.autograd.grad(aux, pred, retain_graph=True)
                    b, = torch.autograd.grad(base, pred, retain_graph=True)
                    base = base + .25*(b.norm()/g.norm().clamp_min(1e-12)).detach()*aux
                opt.zero_grad()
                base.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                opt.step()
            row['arms'][mode] = score(m, panels)
        output['seed'][str(seed)] = row
    output['comparisons'] = {}
    for tag in panels:
        rows = {k:[r['arms'][k][tag] for r in output['seed'].values()] for k in row['arms']}
        output['comparisons'][tag] = {k:summarize(rows,k)['common'] for k in rows if k!='common'}
    (HERE/f'patch-margin-training-{task}.json').write_text(json.dumps(output,allow_nan=False))
    print(task,output['comparisons']['natural'],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
