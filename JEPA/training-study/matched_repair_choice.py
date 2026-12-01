"""Measure how much choosing between equal middle-state repairs depends on the next action."""
import json
import sys

import torch

from forecast_rotation import branch
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def repair_pair(model, history, prefix):
    mid = model.predict(history[:, :2], model.action_encoder(prefix))[:, -1]
    residual = (history[:, 2] - mid).double()
    size = residual.norm(dim=-1, keepdim=True)
    radial = residual / size
    previous_motion = (history[:, 1] - history[:, 0]).double()
    tangent = previous_motion - (previous_motion * radial).sum(-1, keepdim=True) * radial
    assert tangent.norm(dim=-1).min() > 1e-8
    tangent = tangent / tangent.norm(dim=-1, keepdim=True)
    center = mid.double() + .25 * residual
    delta = .25 * size * tangent
    sides = [center - delta, center + delta]
    for origin in (mid, history[:, 2]):
        torch.testing.assert_close((sides[0]-origin).norm(dim=-1), (sides[1]-origin).norm(dim=-1))
    return mid, center, sides

@torch.no_grad()
def measure(model, panel):
    ids, history, prefix, actions, goals, _ = panel
    mid, center, sides = repair_pair(model, history, prefix)
    def predict(x):
        return branch(model, history[:, :2], prefix, actions, x.float()).double()

    predictions = torch.stack([predict(x) for x in sides])
    err = (predictions - goals).square().mean(-1)
    teacher_dist = (predictions - predict(history[:, 2])).square().mean(-1)
    choose = lambda score: err.gather(0, score.argmin(0, keepdim=True).expand(1, *err.shape[1:]))[0]
    fixed = choose(err.mean(-1, keepdim=True))
    oracle = err.min(0).values
    own = choose(teacher_dist)
    permuted = torch.stack([choose(teacher_dist.roll(i, dims=-1)) for i in range(1, goals.shape[1])]).mean(0)
    straight = (predict(center) - goals).square().mean(-1)
    base = (predict(mid) - goals).square().mean((-2,-1)).numpy()
    def difference(a, b):
        return ratios(100 * (a - b).mean(-1).numpy(), base)
    return {
        'ids': ids, 'action_count': actions.shape[1],
        'starts_with_both_preferences': int(((err[0] < err[1]).any(-1) & (err[0] > err[1]).any(-1)).sum()),
        'action_oracle_over_fixed_oracle': difference(fixed, oracle),
        'teacher_over_permuted': difference(permuted, own),
        'teacher_over_straight': difference(straight, own),
        'oracle_over_straight': difference(straight, oracle),
    }


if __name__ == '__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        panels = test_sets(task, set())
        model = model_for(task, panels['shared'][2].shape[-1] // 5).eval().requires_grad_(False)
        results = {name: measure(model, panel) for name, panel in panels.items()}
        (HERE / f'matched-repair-choice-{task}.json').write_text(json.dumps(results, allow_nan=False))
        print(task, {k:v for k,v in results['shared'].items() if k != 'ids'}, flush=True)
