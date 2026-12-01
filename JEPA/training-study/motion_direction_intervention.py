"""Rotate a measured intermediate error toward or away from motion while matching both norms."""
import json
import math
import sys

import torch

from forecast_rotation import branch
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


@torch.no_grad()
def run(task):
    ids, h, pre, options, end, _ = test_sets(task, set())['shared']
    model = model_for(task, options.shape[-1] // 5).eval()
    actual = h[:, 2]
    prediction = model.predict(h[:, :2], model.action_encoder(pre))[:, -1]
    e = (prediction - actual).double()
    motion = (actual - h[:, 1]).double()
    unit = torch.nn.functional.normalize(e)
    axis = torch.nn.functional.normalize(motion)
    cos = (unit * axis).sum(1, keepdim=True)
    transverse = axis - cos * unit
    valid = ((e.norm(dim=1) > 1e-8) & (motion.norm(dim=1) > 1e-8)
             & (transverse.norm(dim=1) > 1e-8) & (cos[:, 0].abs() > 1e-12))
    assert valid.any()
    toward = torch.nn.functional.normalize(transverse) * cos.sign()
    angle = math.pi / 12
    pair = [e * math.cos(angle) + s * toward * e.norm(dim=1, keepdim=True) * math.sin(angle)
            for s in (1, -1)]
    for err in pair:
        torch.testing.assert_close(err.norm(dim=1)[valid], e.norm(dim=1)[valid])
    torch.testing.assert_close((pair[0]-e).norm(dim=1)[valid], (pair[1]-e).norm(dim=1)[valid])
    assert (((pair[0]*axis).sum(1).abs()-(pair[1]*axis).sum(1).abs())[valid] > 0).all()
    next_pair = [branch(model, h, pre, options, (actual.double()+err).float()).double() for err in pair]
    true_mid = branch(model, h, pre, options, actual).double()
    regular = branch(model, h, pre, options, prediction).double()
    result = {'starts': [i for i, v in zip(ids, valid) if v], 'angle_degrees': 15, 'total_starts': len(ids)}
    for name, target in [('propagated', true_mid), ('actual_future', end.double())]:
        def mse(x):
            return (x[valid]-target[valid]).square().mean((1, 2)).numpy()
        result[name + '_gap_pct_of_baseline'] = ratios(100*(mse(next_pair[0])-mse(next_pair[1])), mse(regular))
    (HERE/f'motion-direction-intervention-{task}.json').write_text(json.dumps(result, allow_nan=False))
    print(task, result['propagated_gap_pct_of_baseline'], result['actual_future_gap_pct_of_baseline'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
