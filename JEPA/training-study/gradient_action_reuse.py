"""Test if an executed action's influence on middle-state gradients repeats across starts."""
import json
import numpy as np
import torch

from action_gradient_transfer import gradients, summarize
from action_moment import collect
from method_pilot import HERE, ROOT, model_for, panel
from trace_offset import test_sets


def sq_distance(a, b):
    return torch.cdist(a.double(), b.double()).square()


def run(task):
    logs = [panel(task, ROOT / folder / task / 'observations.npz')
            for folder in ('prospective', 'timing', 'replication')]
    z, raw = [torch.cat([p[j] for p in logs]) for j in (0, 1)]
    train_ids = np.concatenate([p[2] for p in logs])
    assert len(set(train_ids)) == len(train_ids)
    x = z.unfold(1, 4, 1).transpose(2, 3).flatten(0, 1)
    u = raw.unfold(1, 3, 1).transpose(2, 3).flatten(0, 1)
    model = model_for(task, u.shape[-1] // 5).requires_grad_(False).eval()
    with torch.no_grad():
        past = x[:, :3]
        middle = model.predict(past[:, :2], model.action_encoder(u[:, :2]))[:, -1]
    labels, _ = gradients(model, past, u[:, :2], u[:, 2:3], middle, x[:, 3:4])
    labels = labels[:, 0]
    state = past.flatten(1)
    action = u[:, 2]
    ds, da = sq_distance(state, state), sq_distance(action, action)
    ss, sa = ds.median().clamp_min(1e-12), da.median().clamp_min(1e-12)
    ks, ka = (-ds/ss).exp(), (-da/sa).exp()
    # Shared state effects enter the fit so that the action offset competes with a history-only explanation.
    gram = ks + ka + ks*ka
    coef = torch.linalg.solve(gram + torch.eye(len(gram), dtype=gram.dtype), labels-labels.mean(0))
    out = {}
    for tag, (ids, h, prefix, opts, y, _) in test_sets(task, set(train_ids)).items():
        with torch.no_grad():
            mid = model.predict(h[:, :2], model.action_encoder(prefix))[:, -1]
            features = collect(model, h[:, :2], model.action_encoder(prefix))
        g, c = gradients(model, h, prefix, opts, mid, y)
        n, k = opts.shape[:2]
        center = lambda a: a - a.mean(1, keepdim=True)
        g, c = center(g), center(c)
        weight = features.square().sum(-1)
        total = weight * g.square().sum((1,2))
        qstate = (-sq_distance(h.flatten(1), state)/ss).exp()[:, None]
        qaction = (-sq_distance(opts.flatten(0,1), action)/sa).exp().reshape(n,k,-1)
        learned = center(((1+qstate)*qaction) @ coef)
        def scores(pred, test):
            diff = weight[test] * (g[test]-pred).square().sum((1,2))
            return summarize(total[test]-diff, total[test])
        test = torch.arange(n)
        data = dict(n=n, k=k, logs=scores(learned,test), teacher=scores(c,test),
                    wrong_action=scores(learned.roll(1,1),test))
        if torch.equal(opts, opts[:1].expand_as(opts)):
            # Independent starts execute the exact same physical commands. Only this diagnostic uses branch truth.
            split = torch.randperm(n, generator=torch.Generator().manual_seed(117))
            fit, test = split[:n//2], split[n//2:]
            den = sq_distance(h[fit].flatten(1), h[fit].flatten(1)).median().clamp_min(1e-12)
            dist = sq_distance(h[test].flatten(1), h[fit].flatten(1))
            # Weight by training feature-norm squared for the optimal common offset in weight-gradient MSE.
            w = weight[fit]
            fixed = (g[fit]*w[:,None,None]).sum(0)/w.sum()
            nearby = torch.softmax(-dist/den + w.log()[None], 1) @ g[fit].flatten(1)
            data['matched_menu'] = dict(nfit=len(fit), ntest=len(test),
                common=scores(fixed,test), nearby=scores(nearby.reshape_as(g[test]),test),
                wrong=scores(fixed.roll(1,0),test), logs=scores(learned[test],test))
            # Work in each start's own latent frame. A common pairing is a permutation,
            # so both marginal distributions over actions stay exactly uniform.
            import itertools
            ix = torch.arange(k)
            pairings = torch.tensor([p for p in itertools.permutations(range(k))
                                     if all(i != j for i,j in enumerate(p))])
            def pairing(cost):
                return pairings[cost[ix,pairings].mean(1).argmin()]
            gram = g @ g.transpose(1,2)
            global_pair = pairing((gram[fit]*w[:,None,None]).mean(0))
            raw_pair = pairing(opts[0].double() @ opts[0].double().T)
            # Expected sum-square of the mean of two distinct draws, without replacement.
            base = total[test] * ((k-2)/(2*(k-1)))
            def pair_score(permutation):
                pair_mean = (g[test] + g[test][:,permutation])*.5
                loss = weight[test]*pair_mean.square().sum((1,2))
                return summarize(base-loss,base)
            data['pairing'] = dict(gradient=pair_score(global_pair), raw=pair_score(raw_pair),
                                   gradient_order=global_pair.tolist(), raw_order=raw_pair.tolist())
        out[tag] = data
    (HERE/f'gradient-action-reuse-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task, out['shared'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in ('cube','reacher','pusht','tworooms'):
        run(name)
