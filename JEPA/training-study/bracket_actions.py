"""Test whether a centered difference of three logged displacements identifies an action effect."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from choice_pixels import images
from method_pilot import HERE, ROOT, model_for
from physics import environment


def reset(task, env, push, src, i):
    i = int(i)
    if task == 'pusht':
        state = src['state'][2*i].copy()
        push.configure(env, 911+i, state, state[-2:])
        return
    env.reset(seed=911+i)
    if task == 'tworooms':
        env._set_state(src['proprio'][2*i].copy())
        env._set_goal_state(src['proprio'][2*i+1].copy())
    else:
        env.set_state(src['qpos'][2*i].copy(), src['qvel'][2*i].copy())
        if task == 'cube':
            pos = src['qpos'][2*i+1]
            adr = int(env._model.jnt_qposadr[env._model.joint('object_joint_0').id])
            env.set_target_pos(0, pos[adr:adr+3], pos[adr+3:adr+7])
        else:
            env.env.task.target_qpos = None


def bracket(x):
    return x[:, 1] - .5*(x[:, 0]+x[:, 2])


def arm_predictions(model, history, prefix, options):
    n, k = options.shape[:2]
    raw = torch.cat((prefix.repeat_interleave(k, 0), options.flatten(0, 1)[:, None]), 1)
    h = history.repeat_interleave(k, 0)
    return torch.cat([model.predict(x, model.action_encoder(a))[:, -1]
                      for x, a in zip(h.split(40), raw.split(40))]).reshape(n, k, -1)


@torch.no_grad()
def run(task, inspect=None, sources=None, exclude=()):
    env, push = environment(task)
    offset = None
    blocked = set(exclude)
    if task == 'reacher':
        with np.load(HERE/'reacher-appearance-field.npz') as f:
            offset = f['offset']
            blocked.update(f['fit'].tolist())
    rows = {}
    rng = np.random.default_rng(81725)
    try:
        if sources is None:
            sources=[('original', ROOT/'prospective'/task/'observations.npz'), ('fresh', HERE/f'fresh-{task}.npz')]
        for tag, path in sources:
            with np.load(path) as src:
                ids = src['eps']//101 if task == 'pusht' else src['eps']
                chosen = rng.permutation(np.flatnonzero(~np.isin(ids, list(blocked))))[:24]
                assert len(chosen) >= 12
                blocked.update(ids[chosen].tolist())
                model = model_for(task, src['actions'].shape[-1]).eval()
                zlog = torch.from_numpy(src['anchors'][chosen]).double()
                raw = src['actions'][chosen].reshape(len(chosen), 5, 5, -1)
                controls = torch.from_numpy(((raw-src['mean'])/src['sd']).astype('float32')).flatten(2)
                records = {k: src[k] for k in ('state', 'qpos', 'qvel', 'proprio') if k in src.files}
            seq, branches = [], []
            for row, i in enumerate(chosen):
                cmds = raw[row]
                rgb = []
                for j in (2, 1, 3):
                    reset(task, env, push, records, i)
                    if j == 2:
                        rgb.append(env.render().copy())
                    plan = cmds if j == 2 else cmds[[0, 1, j]]
                    for cmd in plan:
                        for tick in cmd:
                            env.step(tick.astype(np.float64))
                        if j == 2:
                            rgb.append(env.render().copy())
                    if j != 2:
                        rgb.append(env.render().copy())
                frame = np.stack(rgb)
                if offset is not None:
                    frame = np.clip(frame.astype(np.int16)+offset, 0, 255).astype(np.uint8)
                px = images(torch.from_numpy(frame)[:, None])[:, 0]
                if px.shape[-2:] != (224, 224):
                    px = F.interpolate(px, (224, 224), mode='bilinear', align_corners=False, antialias=True)
                emb = model.encode({'pixels':px[:, None]})['emb'][:, 0].double()
                seq.append(emb[:6])
                branches.append(emb[[6, 3, 7]])
            z, y = torch.stack(seq), torch.stack(branches)
            if inspect is not None:
                rows[tag] = inspect(model, zlog, z, controls, y, ids[chosen])
                continue
            raw_effect = bracket(y)
            p = bracket(arm_predictions(model, z[:, :3].float(), controls[:, :2], controls[:, 1:4])).double()
            result = {}
            for key, proposal in [('native', p), ('zero', torch.zeros_like(p)),
                                  ('logged', bracket(zlog[:, 2:5]-zlog[:, 1:4])),
                                  ('replayed', bracket(z[:, 2:5]-z[:, 1:4])),
                                  ('shuffled', bracket(zlog[:, 2:5]-zlog[:, 1:4]).roll(1, 0))]:
                residual = proposal-p
                dot = (residual*(raw_effect-p)).sum(1)
                result[key] = dict(target_error=(proposal-raw_effect).square().sum(1).tolist(),
                                   dot=dot.tolist(), move=residual.square().sum(1).tolist(),
                                   alignment=(proposal*raw_effect).sum(1).tolist())
            rows[tag] = dict(ids=ids[chosen].tolist(), truth=raw_effect.square().sum(1).tolist(),
                             action_change=bracket(controls[:, 1:4]).square().sum(1).tolist(), methods=result)
            print(task, tag, len(chosen), flush=True)
    finally:
        env.close()
    if inspect is None:
        (HERE/f'bracket-actions-{task}.json').write_text(json.dumps(rows, allow_nan=False))
    return rows


if __name__ == '__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
