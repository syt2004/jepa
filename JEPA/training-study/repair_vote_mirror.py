"""Reflect the direction-specific head update without changing its training MSE curve."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from forecast_rotation import branch, training_data
from goal_log_odds import rollout
from matched_repair_choice import repair_pair
from method_pilot import HERE, SEEDS, model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from repair_vote_step import adjustment, probes, signed
from trace_offset import test_sets
from witness_switch import pair_metrics


def reflect(x, residual, update):
    left, singular, right = torch.linalg.svd(x, full_matrices=False)
    # Each feature principal component has its own direction of ordinary evidence.
    gradient_axes = torch.nn.functional.normalize(residual.T @ left, dim=0)
    coefficients = update @ right.T
    parallel = gradient_axes * (gradient_axes * coefficients).sum(0)
    twin = (2 * parallel - coefficients) @ right
    torch.testing.assert_close(update.norm(), twin.norm())
    a, b = x @ update.T, x @ twin.T
    torch.testing.assert_close(a.norm(), b.norm())
    torch.testing.assert_close((residual * a).sum(), (residual * b).sum())
    for t in (-1, .25, 1, 2):
        torch.testing.assert_close((residual - t*a).square().mean(), (residual - t*b).square().mean())
    return twin, float((coefficients-parallel).square().sum()/update.square().sum())


@torch.no_grad()
def run(task):
    ids, z, u = training_data(task, set())
    panels = test_sets(task, set())
    primary = set(panels['shared'][0])
    panels['twelve'] = native_bank(task)
    overlap = sorted(primary.intersection(panels['twelve'][0]))
    assert not overlap and all(set(ids).isdisjoint(row[0]) for row in panels.values())
    m = model_for(task, u.shape[-1]//5).eval().requires_grad_(False)
    head = m.pred_proj.net[-1]
    w, b = head.weight.clone(), head.bias.clone()
    turns = []
    for t in range(3):
        h, a = z[:,t:t+3], u[:,t:t+3]
        mid, c, n = probes(m, h, a[:,:2], a[:,2:])
        f = collect(m, torch.cat((h[:,:2], mid[:,None]),1), m.action_encoder(a))
        turns.append((f, head(f.float()).double(), z[:,t+3].double(), c[:,0], n[:,0]))
    columns = [torch.stack(col,1) for col in zip(*turns)]
    frozen = {}
    for tag, (_, h, a, commands, y, _) in panels.items():
        if h.shape[1] < 3:
            continue
        mid, _, sides = repair_pair(m, h, a)
        q, r = [branch(m, h, a, commands, s.float()).double() for s in sides]
        p = branch(m, h, a, commands, mid).double()
        # Selecting the wrong side incurs exactly this cost, with near-ties weighted accordingly.
        gap = (q-y).square().mean(-1) - (r-y).square().mean(-1)
        frozen[tag] = ((r+q)/2, r-q, gap, (p-y).square().mean((1,2)).numpy())
    plans = {tag:{} for tag in panels}
    costs = {tag:{} for tag in frozen}
    checks = []
    for seed in SEEDS:
        ix = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))[:80]
        f, p, y, c, n = [col[ix].flatten(0,1) for col in columns]
        x = torch.cat((f, torch.ones_like(f[:,:1])),dim=1)
        e = y-p
        ordinary = e.T @ x / len(x)
        ordinary *= .1 * e.norm() / (x @ ordinary.T).norm()
        vote = adjustment(p, y, c, n).T @ x
        vote *= ordinary.norm()/vote.norm()
        mirror, fraction = reflect(x, e, vote)
        checks.append({'orthogonal_energy':fraction, 'vote_mse':float((e-x@vote.T).square().mean()),
                       'mirror_mse':float((e-x@mirror.T).square().mean())})
        for mode, step in [('native', torch.zeros_like(vote)),('ordinary', ordinary),('vote', vote),('mirror', mirror)]:
            head.weight.copy_(w + step[:,:-1].to(w))
            head.bias.copy_(b + step[:,-1].to(b))
            for tag, (_, h, pre, cmd, goals, phys) in panels.items():
                yp = rollout(m, h, pre, cmd).double()
                mat = (yp[:,:,None]-goals[:,None].double()).square().mean(-1)
                plans[tag].setdefault(mode, []).append(pair_metrics(mat.numpy(),phys))
                if tag in frozen:
                    center, chord, gap, base = frozen[tag]
                    margin = signed(yp, center, chord)[:,:,0]
                    wrong = (1-torch.sign(margin)*torch.sign(gap))/2
                    costs[tag].setdefault(mode, []).append((wrong*gap.abs()).mean(1).numpy())
    out = {'checks':checks, 'panels':{}}
    for tag, rows in plans.items():
        trial = {'ids':panels[tag][0], 'physical':{k:summarize(rows,k)['vote'] for k in ('native','ordinary','mirror')}}
        if tag in frozen:
            regret = {k:np.mean(v,axis=0) for k,v in costs[tag].items()}
            trial['oracle_regret_saved_pct'] = {k:ratios(100*(v-regret['vote']),frozen[tag][-1]) for k,v in regret.items()}
        out['panels'][tag] = trial
    path = HERE / f'repair-vote-mirror-{task}.json'
    path.write_text(json.dumps(out, allow_nan=False))
    print(task, out['panels']['shared']['physical'], out['panels']['twelve']['physical'], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
