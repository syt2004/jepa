"""Short original-pixel test of passing ensemble-mean credit only to the state encoder."""
import json
import sys
import time

import torch
from torch import nn

from action_plane_summary import summarize
from channel_reference import evaluate, prepare
from method_pilot import HERE, SEEDS
from protected_pixels import images, make_model, resize, SIGReg


def setup(action_dim):
    model = make_model(action_dim)
    for name, layer in model.predictor.named_modules():
        if layer.__class__.__name__=='Attention':
            layer.dropout = .1
        if isinstance(layer,nn.Dropout) and name.startswith('transformer.'):
            layer.p = .1
    return model


def objective(model, z, actions, mode):
    state = z[:,:3]
    target = z[:,1:]
    first = model.predict(state,actions)
    first_loss = (first-target).square().mean()
    if mode=='single':
        return first_loss
    if mode=='two_step':
        rolled = torch.cat((state[:,:2],first[:,1:2]),1)
        second = model.predict(rolled,actions)[:,-1]
        return (first_loss+(second-target[:,-1]).square().mean())/2
    second = model.predict(state,actions)
    average = (first_loss+(second-target).square().mean())/2
    noise = (first-second).square().mean()/2
    correction = torch.autograd.grad(noise,state,retain_graph=True)[0]
    if mode=='check':
        g = torch.autograd.grad(average,state,retain_graph=True)[0]
        wanted = torch.autograd.grad((first,second),state,
            ((second-target).detach()/target.numel(),(first-target).detach()/target.numel()),retain_graph=True)[0]
        torch.testing.assert_close(g-correction,wanted,rtol=1e-4,atol=2e-6)
    # The value is zero. Only the input-side gradient changes for "cross".
    strength = 1. if mode=='cross' else 0.
    return average-strength*((state-state.detach())*correction).sum()


def run(task):
    px,u,ids,test,bank = prepare(task)
    x = resize(px[:64])
    del px
    reg = SIGReg(num_proj=128)
    scores = {}
    start = time.monotonic()
    for seed in SEEDS:
        for mode in ('single','two_step','same','cross'):
            torch.manual_seed(seed)
            m = setup(u.shape[-1])
            opt = torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            gen = torch.Generator().manual_seed(seed+791)
            for j in range(72):
                ix = torch.randperm(64,generator=gen)[:12]
                tt = torch.randint(3,(12,1),generator=gen)+torch.arange(4)
                m.train()
                torch.manual_seed(50177*seed+j)
                record = m.encode({'pixels':images(x[ix[:,None],tt]),'action':u[ix[:,None],tt[:,:3]]})
                z = record['emb']
                set_mode = 'check' if mode=='same' and j==0 else mode
                risk = objective(m,z,record['act_emb'],set_mode)
                torch.manual_seed(seed*139+j)
                loss = risk+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            scores.setdefault(mode,[]).append(evaluate(m,bank))
    out = {'train_ids':ids[:64].tolist(),'test_ids':test.tolist(),'seeds':list(SEEDS),
           'steps':72,'resolution':64,'seconds':time.monotonic()-start,'per_seed_counts':scores,
           'cross_vs':{ref:summarize(scores,ref)['cross'] for ref in scores}}
    (HERE/f'dropout-credit-pixels-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['cross_vs'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
