"""One equal-length update of the shared, deployed output head from original logs only."""
import json
import sys
import numpy as np
import torch

from action_gradient_transfer import gradients, summarize
from action_moment import collect
from action_plane_summary import summarize as accuracy
from method_pilot import HERE, ROOT, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def run(task, angular=False):
    parts = [panel(task, ROOT / name / task / 'observations.npz')
             for name in ('prospective', 'timing', 'replication')]
    z, raw = [torch.cat([p[i] for p in parts]) for i in (0, 1)]
    ids = np.concatenate([p[2] for p in parts])
    assert len(set(ids)) == len(ids)
    fit, cal = torch.randperm(len(ids), generator=torch.Generator().manual_seed(117)).split([80, len(ids)-80])
    # One four-frame window per trajectory. Donors exclude the query trajectory.
    h, prefix, obs, y = z[fit, :3], raw[fit, :2], raw[fit, 2], z[fit, 3]
    model = model_for(task, raw.shape[-1] // 5).requires_grad_(False).eval()
    head = model.pred_proj.net[-1]
    weight = head.weight.detach().clone()
    def rollout(history, actions):
        enc = model.action_encoder(actions)
        p = model.predict(history[:, :2], enc[:, :2])[:, -1]
        q = model.predict(torch.cat((history[:, :2], p[:, None]), 1), enc)[:, -1]
        return p, q
    with torch.no_grad():
        middle, _ = rollout(h, raw[fit, :3])
        features = collect(model, h[:, :2], model.action_encoder(prefix))
    if angular:
        from angular_potential import rotations
        g,_ = gradients(model,h,prefix,obs[:,None],middle,y[:,None])
        changes = rotations((middle-h[:,2]).double(),g[:,0])
    else:
        dst = torch.cdist(h.flatten(1), h.flatten(1))
        dst.fill_diagonal_(float('inf'))
        donor = dst.topk(4, largest=False).indices
        options = torch.cat((obs[:, None], obs[donor]), 1)
        _, c = gradients(model, h, prefix, options, middle, y[:, None].expand(-1, 5, -1))
        change = c[:, 1:].mean(1) - c[:, 0]
        changes = {'matched':change, 'wrong':change.roll(1,0)}
    head.weight.requires_grad_(True)
    factual = torch.zeros_like(weight)
    for ix in torch.arange(len(h)).split(16):
        p, q = rollout(h[ix], raw[fit[ix], :3])
        objective = .5*((p-h[ix, 2]).square().sum()+(q-y[ix]).square().sum())
        factual += torch.autograd.grad(objective, head.weight)[0].detach()
    head.weight.requires_grad_(False)
    directions = {'ordinary': factual.double(), **{key:factual.double()+value.T@features for key,value in changes.items()}}
    # A single step size from ordinary training logs is shared by all three directions.
    directions = {k:v / v.norm() for k,v in directions.items()}
    sets = test_sets(task, set(ids))
    results = {}
    with torch.no_grad():
        def update(key, scale):
            head.weight.copy_(weight - scale * weight.norm() * directions[key].float())
        def risk():
            p, q = rollout(z[cal, :3], raw[cal, :3])
            return float((p-z[cal, 2]).square().mean()+(q-z[cal, 3]).square().mean())
        grid = (0., .0003, .001, .003, .01, .03)
        risks = {}
        for step in grid:
            update('ordinary', step)
            risks[step] = risk()
        selected = min(grid, key=risks.get)
        for key in directions:
            for step in sorted({selected, .003}):
                update(key, step)
                for tag, (_, past, prev, opts, true, dist) in sets.items():
                    count = opts.shape[1]
                    commands = torch.cat((prev.repeat_interleave(count, 0), opts.flatten(0, 1)[:, None]), 1)
                    queries = past.repeat_interleave(count, 0)
                    pred = torch.cat([rollout(queries[ix], commands[ix])[1]
                                      for ix in torch.arange(len(queries)).split(32)]).reshape_as(true)
                    cost = (pred[:, :, None].double()-true[:, None].double()).square().mean(-1).numpy()
                    err = (pred-true).double().square().sum((1,2)).tolist()
                    results.setdefault(tag, {}).setdefault(str(step), {})[key] = (pair_metrics(cost, dist), err)
        head.weight.copy_(weight)
    out = dict(fit=ids[fit].tolist(), cal=ids[cal].tolist(), selected=selected, risk=risks, scores={})
    for tag, trials in results.items():
        out['scores'][tag] = {}
        for step, values in trials.items():
            metrics = {k:[v[0]] for k,v in values.items()}
            errors = {k:torch.tensor(v[1],dtype=torch.double) for k,v in values.items()}
            out['scores'][tag][step] = {ref:dict(
                accuracy=accuracy(metrics, ref)['matched'],
                mse=summarize(errors[ref]-errors['matched'],errors[ref])) for ref in metrics if ref!='matched'}
    stem = 'angular-potential-step' if angular else 'action-gradient-step'
    (HERE / f'{stem}-{task}.json').write_text(json.dumps(out, allow_nan=False))
    print(task, selected, out['scores']['natural'][str(selected)], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in ('cube', 'reacher', 'pusht', 'tworooms'):
        run(name, '--angular' in sys.argv[1:])
