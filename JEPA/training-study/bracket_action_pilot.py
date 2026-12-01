"""Matched-update pixel test of supervising an action contrast from three consecutive commands."""
import json
import sys

import numpy as np
import torch

from bracket_actions import bracket
from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE
from protected_pixels import images, make_model, resize, SIGReg


def run(task, confirm=False, encoder=False, null=False, reference=False):
    px, raw, ids, held, bank = prepare(task)
    px = resize(px[:64])
    raw = raw[:64]
    results = {name:[] for name in ('two_step', 'bracket', 'shuffle', 'time_only')}
    seeds = [117, 941, 2027]
    first_bank = bank
    first_held = held.tolist()
    if confirm:
        from action_frame_coordinates import run as render
        held, first, _, goals, cmd, dist = render(task, True, set(ids)|set(held), return_images=True)
        cmd = torch.from_numpy(cmd)
        torch.testing.assert_close(cmd[:, :, 0], cmd[:, :1, 0].expand_as(cmd[:, :, 0]))
        torch.testing.assert_close(cmd[:, :, 1], cmd[:1, :, 1].expand_as(cmd[:, :, 1]))
        bank = (resize(torch.from_numpy(first)[:, None]), cmd[:, 0, :1], cmd[0, :, 1],
                resize(torch.from_numpy(goals)), torch.from_numpy(dist))
        held = np.asarray(held)
        assert set(held).isdisjoint(first_held) and set(held).isdisjoint(ids[:64])
        seeds = [613, 1543, 3301]
        results['extra_factual'] = []
    if encoder:
        results = {name:[] for name in ('encoder', 'encoder_shuffle', 'encoder_zero')}
    if null:
        results = {name:[] for name in ('predictor_zero', 'predictor_negative')}
    if reference:
        from bracket_reference import reference_predictions
        results = {name:[] for name in ('reference','foreign_drift','residual_transport')}
    for seed in seeds:
        rng = torch.Generator().manual_seed(seed+95)
        batches = [(torch.randperm(64, generator=rng)[:16],
                    torch.randint(2, (16, 1), generator=rng)+torch.arange(5)) for _ in range(48)]
        for mode in results:
            torch.manual_seed(seed)
            model = make_model(raw.shape[-1])
            reg = SIGReg(num_proj=128)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
            for j, (idx, t) in enumerate(batches):
                torch.manual_seed(seed*379+j)
                model.train()
                z = model.encode({'pixels':images(px[idx[:, None], t])})['emb']
                u = model.action_encoder(raw[idx[:, None], t[:, :4]])
                one = model.predict(z[:, :3], u[:, :3])
                loss = (one-z[:, 1:4]).square().mean()+.09*reg(z.transpose(0, 1))
                model.pred_proj.eval()
                mid = model.predict(z[:, :2], u[:, :2])[:, -1:]
                imagined = torch.cat((z[:, :2], mid), 1)
                end = model.predict(imagined, u[:, :3])[:, -1]
                loss = loss+(end-z[:, 3]).square().mean()
                if mode == 'extra_factual':
                    future = model.predict(z[:,1:4], u[:,1:4])[:,-1]
                    loss = loss+(future-z[:,4]).square().mean()
                elif mode != 'two_step':
                    observed = bracket(z[:, 2:5]-z[:, 1:4])
                    target = observed.detach()
                    cmds = torch.cat((u[:, None, :2].expand(-1, 3, -1, -1),
                                      u[:, 1:4, None]), 2).flatten(0, 1)
                    if mode == 'time_only':
                        # Same contrast operator, three factual origins, with three-token
                        # causal context wherever available (the first has only two).
                        forecasts = [model.predict(z[:, max(0,s-2):s+1],
                                                   u[:, max(0,s-2):s+1])[:, -1] for s in (1,2,3)]
                        predicted = bracket(torch.stack(forecasts,1)-z[:,1:4])
                    else:
                        q = model.predict(z[:, :3].repeat_interleave(3, 0), cmds)[:, -1]
                        predicted = bracket(q.reshape(len(idx), 3, -1))
                    if reference:
                        with torch.no_grad():
                            chosen = u[:,1:4] if mode=='residual_transport' else u[:,2:3].expand(-1,3,-1)
                            fixed = reference_predictions(model,z,u,chosen)
                            target = bracket(z[:,2:5]-fixed)
                            if mode=='residual_transport':
                                target = predicted.detach()+target
                            elif mode=='foreign_drift':
                                drift = observed.detach()-target
                                target = observed.detach()-drift.roll(1,0)
                    elif mode.startswith('encoder'):
                        target = predicted.detach()
                        if mode == 'encoder_shuffle':
                            target = target.roll(1, 0)
                        elif mode == 'encoder_zero':
                            target = torch.zeros_like(target)
                        predicted = observed
                    elif mode == 'shuffle':
                        target = target.roll(1, 0)
                    elif mode == 'predictor_zero':
                        target = torch.zeros_like(target)
                    elif mode == 'predictor_negative':
                        target = -target
                    loss = loss+(predicted-target).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            scores = assess(model, bank)
            if confirm:
                scores['original'] = assess(model, first_bank)
            results[mode].append(scores)
        print(task, seed, flush=True)
    stem = 'bracket-repeat' if confirm else 'bracket-short'
    if encoder:
        stem += '-encoder'
    if null:
        stem += '-null'
    if reference:
        stem += '-reference'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(dict(
        train=ids[:64].tolist(), held=held.tolist(), first=first_held, steps=48, seeds=seeds, results=results),allow_nan=False))


if __name__ == '__main__':
    torch.set_num_threads(1)
    run(sys.argv[1], '--confirm' in sys.argv, '--encoder' in sys.argv, '--null' in sys.argv, '--reference' in sys.argv)
