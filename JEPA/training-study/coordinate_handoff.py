"""Paired intermediate-state interventions. The final reader and goal metric stay fixed."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics


class Handoff(nn.Module):
    def __init__(self, dimension, action_dim, seed, mode, rank=8):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.axes = nn.Parameter(torch.randn(dimension, rank, generator=gen) / dimension**.5)
        self.writer = nn.Linear(dimension + action_dim, rank)
        nn.init.zeros_(self.writer.weight)
        nn.init.zeros_(self.writer.bias)
        self.mode = mode
        if mode == 'free':
            self.gain = nn.Parameter(torch.ones(rank))
        if mode == 'fixed':
            self.axes.requires_grad_(False)

    def forward(self, old, action, proposed):
        q = torch.linalg.qr(self.axes, mode='reduced').Q
        change = self.writer(torch.cat([old, action], -1))
        if self.mode != 'add':
            discrepancy = (proposed - old) @ q
            change = change - (discrepancy * self.gain if self.mode == 'free' else discrepancy)
        if self.mode == 'routed':
            change = change * self.authority
        return proposed + change @ q.T


def endpoint(model, history, actions, middle):
    return model.predict(torch.cat((history, middle[:, None]), 1), actions)[:, -1]


@torch.no_grad()
def allocation(model,h,a,p,target,action,edit,q):
    base = endpoint(model,h,a,p)
    proposal = (edit(h[:,-1],action,p)-p)@q
    changes = []
    for j in range(q.shape[1]):
        d = proposal[:,j:j+1]*q[:,j]
        plus = endpoint(model,h,a,p+d)
        minus = endpoint(model,h,a,p-d)
        changes.append(((plus-minus)/2).flatten())
    X = torch.stack(changes,1).double()
    target = (target-base).flatten().double()
    H, b = (X.T@X).numpy(),(X.T@target).numpy()
    scalar = np.clip(b.sum()/max(H.sum(),1e-16),0,1)
    g = np.full(len(b),scalar)
    norm = max(np.diag(H).max(),1e-16)
    weights = g.copy()
    for _ in range(2000):
        for j in range(len(b)):
            if H[j,j] > 1e-15*norm:
                weights[j] = np.clip(weights[j]+(b[j]-H[j]@weights)/H[j,j],0,1)
        projected = np.clip(weights+(b-H@weights)/norm,0,1)
        if np.max(np.abs(projected-weights)) < 1e-9:
            break
    else:
        raise RuntimeError('Bounded calibration did not reach the projected-gradient tolerance.')
    return {'shared':g, 'per_axis':weights, 'misassigned':np.roll(weights,1)}


def run(task, steps, experiment):
    parts = [panel(task, ROOT / name / task / 'observations.npz')
             for name in ('prospective', 'timing', 'replication')]
    z, raw = (torch.cat([p[i] for p in parts]) for i in (0, 1))
    ids = np.concatenate([p[2] for p in parts])
    assert len(ids) == len(set(ids))
    model = model_for(task, raw.shape[-1] // 5).eval().requires_grad_(False)
    x = z.unfold(1, 4, 1).transpose(2, 3).flatten(0, 1)
    u = raw.unfold(1, 3, 1).transpose(2, 3).flatten(0, 1)
    a = model.action_encoder(u).detach()
    raw_mid = model.predict(x[:, :2], a[:, :2])[:, -1].detach()
    if experiment in ('sensitive','carry','ridge','route'):
        # Hutchinson sketches of the future reader's input Gram matrix. Train clips only.
        generator = torch.Generator().manual_seed(81319)
        gram = torch.zeros(raw_mid.shape[-1],raw_mid.shape[-1],dtype=torch.float64)
        for h,ac,middle in zip(x[:,:2].split(24),a.split(24),raw_mid.split(24)):
            variable = middle.detach().requires_grad_()
            y = endpoint(model,h,ac,variable)
            for probe in range(8):
                sign = torch.randint(2, y.shape, generator=generator).to(y)*2-1
                g, = torch.autograd.grad(y, variable, sign, retain_graph=probe<7)
                gram += g.double().T @ g.double()
        basis = torch.linalg.eigh(gram)[1][:,-8:].float()
    tests = test_sets(task, set(ids))
    fresh, commands, fresh_ids = panel(task, HERE / f'fresh-{task}.npz')
    assert not set(fresh_ids) & set(ids)
    af = model.action_encoder(commands)
    histories = {}
    for tag, (test_ids, pre, previous, options, goals, distances) in tests.items():
        n, k = options.shape[:2]
        h = pre[:, :2].repeat_interleave(k, 0)
        branch_actions = torch.cat((previous[:, None].expand(n, k, 2, -1), options[:, :, None]), 2)
        encoded = model.action_encoder(branch_actions.flatten(0, 1))
        middle = model.predict(pre[:, :2], model.action_encoder(previous))[:, -1]
        histories[tag] = (test_ids, h, previous[:, -1].repeat_interleave(k, 0), encoded,
                          middle.repeat_interleave(k, 0), goals, distances)

    @torch.no_grad()
    def evaluate(edit):
        def move(old, action, proposal):
            return edit(old, action, proposal) if edit is not None else proposal
        rows = {}
        for tag, (_, h, action, enc, middle, goals, dist) in histories.items():
            corrected = move(h[:, -1], action, middle)
            p = torch.cat([endpoint(model, v, b, c) for v,b,c in
                           zip(h.split(64), enc.split(64), corrected.split(64))]).reshape_as(goals)
            cost = (p.double()[:, :, None] - goals.double()[:, None]).square().mean(-1)
            rows[tag] = pair_metrics(cost.numpy(), dist)
        h = fresh[:, :2]
        p = model.predict(h, af[:, :2])[:, -1]
        q = move(h[:, -1], commands[:, 1], p)
        y = endpoint(model, h, af[:, :3], q)
        real = fresh[:, 2]
        clean = move(h[:, -1], commands[:, 1], real)
        rows['observed'] = dict(
            middle=(q-real).square().mean(-1).tolist(),
            end=(y-fresh[:, 3]).square().mean(-1).tolist(),
            clean_motion=(clean-real).square().mean(-1).tolist(),
            second_edit=(move(h[:, -1], commands[:, 1], q)-q).square().mean(-1).tolist())
        if edit is not None and edit.mode == 'replace':
            torch.testing.assert_close(move(h[:, -1], commands[:, 1], q), q, rtol=2e-5, atol=2e-6)
        return rows

    @torch.no_grad()
    def diagnose(edit):
        results = {}
        for group, source in [('fresh', HERE / f'fresh-{task}.npz'),
                              ('holdout', HERE / f'separation-holdout-{task}.npz')]:
            zz, uu, ii = panel(task, source)
            assert not set(ii) & set(ids)
            aa = model.action_encoder(uu[:, :3])
            h, truth = zz[:, :2], zz[:, 2]
            p = model.predict(h, aa[:, :2])[:, -1]
            axes = torch.linalg.qr(edit.axes, mode='reduced').Q
            er = truth-p
            in_span = (er @ axes) @ axes.T
            outside = er-in_span
            length = torch.minimum(in_span.norm(dim=-1,keepdim=True), outside.norm(dim=-1,keepdim=True))
            eq = lambda v: v * (length/v.norm(dim=-1,keepdim=True).clamp_min(1e-12))
            learned = edit(h[:, -1], uu[:, 1], p)
            candidates = dict(native=p, learned=learned, exact_span=p+in_span,
                              equal_span=p+eq(in_span), equal_outside=p+eq(outside), exact_all=truth)
            row = {}
            for name, mid in candidates.items():
                y = endpoint(model,h,aa,mid)
                row[name] = (y-zz[:,3]).square().mean(-1).tolist()
            row['ids'] = ii.tolist()
            row['span_error'] = in_span.square().mean(-1).tolist()
            row['writer_error'] = (learned-p-in_span).square().mean(-1).tolist()
            row['total_error'] = er.square().mean(-1).tolist()
            for name, direction in [('span', in_span), ('outside', outside)]:
                delta = .1 * eq(direction)
                plus = endpoint(model,h,aa,p+delta)
                minus = endpoint(model,h,aa,p-delta)
                row[name+'_response'] = ((plus-minus).square().sum(-1) /
                    (4*delta.square().sum(-1)).clamp_min(1e-12)).tolist()
            torch.testing.assert_close(eq(in_span).norm(dim=-1),eq(outside).norm(dim=-1))
            results[group] = row
        return results

    out = dict(task=task, steps=steps, fresh=fresh_ids.tolist(), train=ids.tolist(),
               test={key: list(v[0]) for key,v in histories.items()},
               native=evaluate(None), seeds={})
    if experiment in ('ridge','route'):
        reg = Handoff(x.shape[-1],u.shape[-1],117,'sensitive').requires_grad_(False)
        reg.axes.copy_(basis)
        q = torch.linalg.qr(reg.axes,mode='reduced').Q
        k = torch.cat([x[:,1],u[:,1]],-1).double()
        groups = torch.arange(len(x)).reshape(len(ids),3)
        # The basis uses training logs only. A second group split selects ridge strength.
        for seed in SEEDS:
            eps = np.random.default_rng(seed).permutation(len(ids))
            tr, val = groups[eps[:80]].flatten(),groups[eps[80:]].flatten()
            mu = k[tr].mean(0)
            U,s,Vh = torch.linalg.svd(k[tr]-mu, full_matrices=False)
            out['seeds'][str(seed)] = {}
            for mode,baseline in [('sensitive',x[:,1]),('add',raw_mid)]:
                if experiment == 'route' and mode == 'add':
                    continue
                reg.mode = mode
                target = ((x[:,2]-baseline)@q).double()
                mean = target[tr].mean(0)
                best = None
                for lam in (1e-4,.001,.01,.1,1.,10.):
                    coef = Vh.T @ ((s/(s.square()+lam*s.square().mean()))[:,None] *
                                    (U.T @ (target[tr]-mean)))
                    bias = mean-mu@coef
                    reg.writer.weight.copy_(coef.T.float())
                    reg.writer.bias.copy_(bias.float())
                    mid = reg(x[val,1],u[val,1],raw_mid[val])
                    end = endpoint(model,x[val,:2],a[val],mid)
                    mse = float((end-x[val,3]).square().mean())
                    if best is None or mse<best[0]:
                        best = mse,lam,coef,bias
                _,pen,coef,bias = best
                reg.writer.weight.copy_(coef.T.float())
                reg.writer.bias.copy_(bias.float())
                if experiment == 'ridge':
                    out['seeds'][str(seed)][mode] = dict(selection=pen,test=evaluate(reg),diagnosis=diagnose(reg))
                else:
                    rules = allocation(model,x[val,:2],a[val],raw_mid[val],x[val,3],u[val,1],reg,q)
                    reg.mode = 'routed'
                    for name,values in rules.items():
                        reg.authority = torch.tensor(values.copy(),dtype=q.dtype)
                        out['seeds'][str(seed)][name] = dict(selection=pen,weights=values.tolist(),test=evaluate(reg))
        (HERE / f'coordinate-handoff-{experiment}-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
        print(experiment,task,flush=True)
        return
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        batches = [3*torch.randperm(len(ids), generator=rng)[:24]
                   + torch.randint(3,(24,),generator=rng) for _ in range(steps)]
        split = {}
        modes = {'main':('add','replace'), 'carry':('add',), 'sensitive':('sensitive',),
                 'diagnosis':('replace',), 'controls':('free','fixed')}[experiment]
        for mode in modes:
            edit = Handoff(x.shape[-1], u.shape[-1], seed, mode)
            if experiment in ('sensitive','carry'):
                edit.axes.requires_grad_(False).copy_(basis)
            optimizer = torch.optim.AdamW(edit.parameters(), lr=.002, weight_decay=.001)
            for ix in batches:
                old = x[ix, 1]
                q = edit(old, u[ix, 1], raw_mid[ix])
                pred = endpoint(model, x[ix, :2], a[ix], q)
                loss = (q-x[ix,2]).square().mean() + (pred-x[ix,3]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(edit.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            split[mode] = diagnose(edit) if experiment == 'diagnosis' else evaluate(edit)
            if experiment == 'sensitive':
                split['diagnosis'] = diagnose(edit)
        out['seeds'][str(seed)] = split
    suffix = {'main':'', 'diagnosis':'-oracle'}.get(experiment,'-'+experiment)
    kind = 'coordinate-handoff'+suffix
    path = HERE / f'{kind}-{task}.json'
    path.write_text(json.dumps(out, allow_nan=False), encoding='utf8')
    print(task, path.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tasks', nargs='+')
    parser.add_argument('--steps', type=int, default=96)
    group = parser.add_mutually_exclusive_group()
    for name in ('controls','diagnosis','sensitive','carry','ridge','route'):
        group.add_argument('--'+name, dest='experiment', action='store_const', const=name)
    parser.set_defaults(experiment='main')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for task in args.tasks:
        run(task, args.steps, args.experiment)
