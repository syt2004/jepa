"""Fixed PushT replication with fresh seeds, paired starting states and action menus."""
import json

import numpy as np
import torch

from action_frame_coordinates import run as replay
from channel_reference import evaluate, prepare
from dropout_credit_pixels import objective, setup
from method_pilot import HERE
from protected_pixels import SIGReg, images, resize
from target_shortening import routed_loss


SEEDS = (523, 1537, 3929, 6151, 8191, 12007)
MODES = ('single', 'two_step', 'protected', 'shuffled')


def fit(x, actions, seed, mode):
    torch.manual_seed(seed)
    model = setup(actions.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
    reg = SIGReg(num_proj=128)
    gen = torch.Generator().manual_seed(seed + 791)
    for j in range(72):
        ix = torch.randperm(64, generator=gen)[:12]
        t = torch.randint(3, (12, 1), generator=gen) + torch.arange(4)
        model.train()
        torch.manual_seed(50177 * seed + j)
        out = model.encode({'pixels': images(x[ix[:, None], t]), 'action': actions[ix[:, None], t[:, :3]]})
        z, ac = out['emb'], out['act_emb']
        if mode in ('single', 'two_step'):
            loss = objective(model, z, ac, mode)
        else:
            prev, target = z[:, :3], z[:, 1:]
            loss = routed_loss(model.predict(prev, ac), prev, target, mode)
        torch.manual_seed(seed * 139 + j)
        loss = loss + .09 * reg(z.transpose(0, 1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return model


def compare(rows, ref):
    counts = lambda arm, key: np.array([r[key] for r in rows[arm]])
    trials = counts(ref, 'trials')
    assert (trials == counts('protected', 'trials')).all() and (trials == trials[0]).all()
    delta = counts('protected', 'correct') - counts(ref, 'correct')
    per_seed = 100 * delta.sum(1) / trials.sum(1)
    rng = np.random.default_rng(659807)
    s = rng.integers(len(delta), size=(10000, len(delta), 1))
    e = rng.integers(delta.shape[1], size=(10000, 1, delta.shape[1]))
    draw = 100 * delta[s, e].sum((1, 2)) / trials[s, e].sum((1, 2))
    return {'pp': per_seed.mean().item(), 'per_seed': per_seed.tolist(),
            'paired_seed_start_ci': np.quantile(draw, [.025, .975]).tolist()}


def main():
    torch.set_num_threads(2)
    px, actions, train, test, original = prepare('pusht')
    x = resize(px[:64])
    del px
    excluded = set(train[:64]) | set(test)
    ids, _, h, pre, commands, goals, _, distances = replay('pusht', repeat=True,
        compact_blocked=excluded, plane_experiment=True, order_experiment=True,
        donor_offset=12, order_pixels=True)
    assert set(ids).isdisjoint(excluded)
    torch.testing.assert_close(commands, original[2])
    panels = {'original': original, 'fresh': (h, pre, commands, goals, torch.from_numpy(distances))}
    rows = {tag: {mode: [] for mode in MODES} for tag in panels}
    for seed in SEEDS:
        for mode in MODES:
            model = fit(x, actions, seed, mode)
            for tag, panel in panels.items():
                rows[tag][mode].append(evaluate(model, panel))
        print(seed, 'finished', flush=True)
    result = {'seeds': SEEDS, 'train': train[:64].tolist(), 'original': test.tolist(), 'fresh': ids,
              'steps': 72, 'counts': rows, 'contrasts': {
                  tag: {ref: compare(v, ref) for ref in ('single', 'two_step', 'shuffled')}
                  for tag, v in rows.items()}}
    (HERE / 'target-shortening-replication-pusht.json').write_text(json.dumps(result, allow_nan=False))
    print(result['contrasts'], flush=True)


if __name__ == '__main__':
    main()
