"""Can the observed middle frame predict which part of a factual gradient changes with the action?"""
import json
import numpy as np
import torch

from action_moment import collect
from method_pilot import HERE, model_for
from trace_offset import test_sets


def gradients(model, history, prefix, actions, middle, target):
    count = actions.shape[1]
    flat_actions = torch.cat((prefix.repeat_interleave(count, 0),
                              actions.flatten(0, 1)[:, None]), dim=1)
    true_state = history[:, -1].repeat_interleave(count, 0)
    initial = history[:, :-1].repeat_interleave(count, 0)
    middles = middle.repeat_interleave(count, 0)
    actual, reference = [], []
    for ids in torch.arange(len(flat_actions)).split(32):
        with torch.no_grad():
            commands = model.action_encoder(flat_actions[ids])
            teacher = model.predict(torch.cat((initial[ids], true_state[ids, None]), 1), commands)[:, -1]
        p = middles[ids].detach().requires_grad_(True)
        output = model.predict(torch.cat((initial[ids], p[:, None]), 1), commands)[:, -1]
        for endpoint, result, retain in ((target.flatten(0, 1)[ids], actual, True),
                                         (teacher, reference, False)):
            gradient, = torch.autograd.grad(output, p, (output - endpoint).detach(), retain_graph=retain)
            result.append(gradient.detach())
    return [torch.cat(v).reshape_as(target).double() for v in (actual, reference)]


def summarize(values, denominator):
    num, den = values.numpy(), denominator.numpy()
    rng = np.random.default_rng(808)
    idx = rng.integers(len(num), size=(4000, len(num)))
    draws = 100 * num[idx].sum(1) / den[idx].sum(1)
    return [round(v, 3) for v in (100 * num.sum() / den.sum(), *np.quantile(draws, [.025, .975]))]


def action_fraction(actual, features):
    """Trace law of total variance for the shared weight, with one action uniform per start."""
    mean = actual.mean(1)
    within = (actual - mean[:, None]).square().sum(2).mean(1)
    feature_energy = features.square().sum(1)
    within = within * feature_energy
    second = actual.square().sum(2).mean(1) * feature_energy
    gram = (mean @ mean.T) * (features @ features.T)
    n = len(actual)
    weights = np.random.default_rng(808).multinomial(n, np.full(n, 1/n), 4000) / n
    weights = torch.from_numpy(np.vstack([np.full(n, 1/n), weights]))
    total = weights @ second - ((weights @ gram)*weights).sum(1)
    ratio = (weights @ within) / total
    assert ratio.min() >= -1e-9 and ratio.max() <= 1+1e-9
    lo, hi = np.quantile(ratio[1:].numpy(), [.025, .975])
    return [round(100*float(v), 3) for v in (ratio[0], lo, hi)]


def run(task):
    panels = test_sets(task, set())
    model = model_for(task, panels['natural'][3].shape[-1] // 5).eval().requires_grad_(False)
    result = {}
    for tag, (ids, h, prefix, actions, y, _) in panels.items():
        assert len(set(ids)) == len(ids)
        with torch.no_grad():
            middle = model.predict(h[:, :-1], model.action_encoder(prefix))[:, -1]
            features = collect(model, h[:, :-1], model.action_encoder(prefix))
        g, c = gradients(model, h, prefix, actions, middle, y)
        fraction = action_fraction(g, features)
        g = g - g.mean(1, keepdim=True)
        c = c - c.mean(1, keepdim=True)
        variance = g.square().sum((1, 2))
        proxy = c.square().sum((1, 2))
        alignment = (g*c).sum((1, 2))
        # Fixed scale 1. The exact action menu mean is an optimistic reference.
        # For independent uniform reference draws, one draw adds Var(c) to the variance.
        gain = 2*alignment - proxy
        permuted = c.roll(1, 1)
        exact = (g - c).square().sum((1, 2))
        torch.testing.assert_close(gain, variance - exact)
        result[tag] = dict(ids=ids, actions=actions.shape[1], writer_action_share=fraction,
                           full=summarize(gain, variance),
                           single=summarize(gain-proxy, variance),
                           shuffled=summarize(2*(g*permuted).sum((1, 2))-proxy, variance),
                           g2=variance.tolist(), c2=proxy.tolist(), gc=alignment.tolist())
    (HERE / f'action-gradient-transfer-{task}.json').write_text(json.dumps(result, allow_nan=False))
    print(task, {k:v['full'] for k,v in result.items()}, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in ('cube', 'reacher', 'pusht', 'tworooms'):
        run(name)
