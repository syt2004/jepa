"""Measure cancellation of the two history errors in the task's physical coordinates."""
import json
import sys

import numpy as np

from bracket_actions import reset
from method_pilot import HERE, ROOT
from physics import environment
from task_units import FIELD, native


def delta(task, a, b):
    x = np.asarray(a, dtype=float)-np.asarray(b, dtype=float)
    if task == 'reacher':
        return np.arctan2(np.sin(x), np.cos(x))/.05
    if task == 'pusht':
        x[..., :4] /= 20
        x[..., 4] = np.arctan2(np.sin(x[..., 4]), np.cos(x[..., 4]))/(np.pi/9)
    return x


def endpoint(task, env, obs):
    if task == 'pusht':
        return native(task, obs['state']).copy()
    if task == 'reacher':
        return env.info['qpos'].copy()
    if task == 'cube':
        return env._data.joint('object_joint_0').qpos[:3].copy()
    return env.agent_position.numpy().copy()


def run(task):
    rng = np.random.default_rng(81725)
    blocked = set()
    if task == 'reacher':
        with np.load(HERE/'reacher-appearance-field.npz') as f:
            blocked.update(f['fit'].tolist())
    results = {}
    env, push = environment(task)
    try:
        for tag, path in [('original', ROOT/'prospective'/task/'observations.npz'), ('fresh', HERE/f'fresh-{task}.npz')]:
            with np.load(path) as f:
                ids = f['eps']//101 if task == 'pusht' else f['eps']
                which = rng.permutation(np.flatnonzero(~np.isin(ids, list(blocked))))[:24]
                blocked.update(ids[which].tolist())
                actions = f['actions'].reshape(len(ids),5,5,-1)
                states = {k:f[k] for k in ('qpos','qvel','state','proprio') if k in f.files}
            rows = []
            for i in which:
                turns = actions[i]
                alternatives = []
                for j in (2, 1, 3):
                    reset(task, env, push, states, i)
                    q = [native(task, states[FIELD[task]][2*i]).copy()]
                    for cmd in (turns if j == 2 else turns[[0,1,j]]):
                        for tick in cmd:
                            obs, *_ = env.step(tick.astype(np.float64))
                        q.append(endpoint(task, env, obs))
                    if j == 2:
                        factual = np.stack(q)
                    else:
                        np.testing.assert_allclose(q[2], factual[2], atol=1e-5, rtol=1e-6)
                        alternatives.append(q[-1])
                center = delta(task, factual[3], factual[2])
                same = delta(task, np.stack(alternatives), factual[2])
                sides = delta(task, factual[[2,4]], factual[[1,3]])
                left, right = sides-same
                effect = center-same.mean(0)
                error = center-sides.mean(0)-effect
                np.testing.assert_allclose(error, -(left+right)/2, atol=1e-12)
                sq = lambda v:float(v@v)
                rows.append(dict(effect=sq(effect),error=sq(error),one_side=(sq(left)+sq(right))/2,
                                 covariance=float(left@right)))
            results[tag] = dict(ids=ids[which].tolist(),rows=rows)
    finally:
        env.close()
    (HERE/f'bracket-physics-{task}.json').write_text(json.dumps(results, allow_nan=False))


if __name__ == '__main__':
    run(sys.argv[1])
