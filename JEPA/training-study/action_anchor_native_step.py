"""A matched factual/alternative target in the original teacher-forced objective."""
import sys

import torch

from factual_action_anchor_dynamics import run


def objective(model, states, actions, mode):
    ac = model.action_encoder(actions)
    native = model.predict(states[:, :3], ac)
    counter = torch.cat((ac[:, :2], ac[:, 2:].roll(1, 0)), 1)
    alt = model.predict(states[:, :3], counter)[:, -1]
    real = states[:, 2]
    observed_end = states[:, 3]
    with torch.no_grad():
        mid = native[:, 1]
        def read(state, act):
            return model.predict(torch.cat((states[:, :2], state[:, None]), 1), act)[:, -1]
        p = read(mid, ac)
        chord = p-native[:, 2]
        frac = (((p-observed_end)*chord).sum(-1,keepdim=True)/
                chord.square().sum(-1,keepdim=True).clamp_min(1e-20)).clamp(0,1)
        if mode == 'observed':
            target = observed_end + (alt-native[:, 2])
        else:
            if mode == 'wrong_start':
                frac = frac.roll(1,0)
            elif mode == 'predicted':
                frac = torch.zeros_like(frac)
            state = mid+frac*(real-mid)
            target = observed_end+(read(state,counter)-read(state,ac))
    losses = (native-states[:,1:]).square().mean(-1)
    alt_err = (alt-target).square().mean(-1)
    if mode == 'one':
        return (native-states[:,1:]).square().mean()+0*alt_err.mean()
    return (losses[:,:2].sum(1)+.5*(losses[:,2]+alt_err)).mean()/3


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task, objective, ('one','observed','wrong_start','predicted','fitted'),
            'action-anchor-native-step')
