"""Paired pixel training with rigid alignment after encoder updates and a matched damping control."""
import json
import sys

import numpy as np
import torch
from torch import nn

from action_plane_summary import summarize
from channel_reference import evaluate,prepare
from dropout_credit_pixels import setup
from encoder_rotation_step import rotation
from method_pilot import HERE,SEEDS
from prefix_news_probe import ratios
from protected_pixels import images,resize,SIGReg


class OrientedProjector(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head = head
        self.register_buffer('basis',torch.eye(head.net[-1].out_features,dtype=torch.double))

    def forward(self,x):
        return self.head(x)@self.basis.to(x)


@torch.no_grad()
def peek(model,pixels,step_seed):
    # Repeat the training-time view without performing a second update of running statistics.
    bn = model.projector.head.net[1]
    active = bn.track_running_stats
    bn.track_running_stats = False
    try:
        torch.manual_seed(step_seed)
        return model.encode({'pixels':pixels})['emb']
    finally:
        bn.track_running_stats = active


def run(task):
    raw,u,ids,test,bank = prepare(task)
    x = resize(raw[:64])
    del raw
    saved = json.loads((HERE/f'dropout-credit-pixels-{task}.json').read_bytes())
    assert saved['train_ids']==ids[:64].tolist() and saved['test_ids']==test.tolist() and saved['seeds']==list(SEEDS)
    scores = {k:saved['per_seed_counts'][k] for k in ('single','two_step')}
    diagnostics = {}
    for seed in SEEDS:
        for mode in ('aligned','damped','shuffled'):
            torch.manual_seed(seed)
            model = setup(u.shape[-1])
            model.projector = OrientedProjector(model.projector)
            vis = list(model.encoder.parameters())+list(model.projector.parameters())
            opt = torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            rng = torch.Generator().manual_seed(seed+791)
            shuffle = torch.randperm(48,generator=torch.Generator().manual_seed(739))
            reg = SIGReg(num_proj=128)
            stats = []
            for j in range(72):
                ix = torch.randperm(64,generator=rng)[:12]
                tt = torch.randint(3,(12,1),generator=rng)+torch.arange(4)
                model.train()
                pixels = images(x[ix[:,None],tt])
                step_seed = 50177*seed+j
                torch.manual_seed(step_seed)
                record = model.encode({'pixels':pixels,'action':u[ix[:,None],tt[:,:3]]})
                z = record['emb']
                pred = model.predict(z[:,:3],record['act_emb'])
                torch.manual_seed(seed*139+j)
                loss = (pred-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                old = z.detach().double()
                if j==0:
                    torch.testing.assert_close(peek(model,pixels,step_seed).double(),old)
                if mode=='damped':
                    previous = [p.detach().clone() for p in vis]
                opt.step()
                with torch.no_grad():
                    current = peek(model,pixels,step_seed).double()
                    q = rotation(current,old)
                    drift = (current-old).norm().clamp_min(1e-20)
                    relative = ((current@q-old).norm()/drift).clamp(max=1.)
                    if mode=='damped':
                        for p,p0 in zip(vis,previous):
                            p.lerp_(p0,1.-float(relative))
                        measured = (peek(model,pixels,step_seed).double()-old).norm()/drift
                    else:
                        applied = q if mode=='aligned' else q[shuffle][:,shuffle]
                        model.projector.basis.copy_(model.projector.basis@applied)
                        measured = (current@applied-old).norm()/drift
                    stats.append([float(relative),float(measured)])
            scores.setdefault(mode,[]).append(evaluate(model,bank))
            diagnostics.setdefault(mode,[]).append(np.mean(stats,axis=0).tolist())
    physical = {k:summarize(scores,k)['aligned'] for k in scores}
    regret = {k:np.mean([v['regret'] for v in rows],axis=0) for k,rows in scores.items()}
    out = {'train_ids':ids[:64].tolist(),'test_ids':test.tolist(),'seeds':list(SEEDS),'steps':72,
           'drift_ratio':diagnostics,'per_seed_counts':scores,'physical':physical,
           'regret_saved_pct':{k:ratios(100*(v-regret['aligned']),v) for k,v in regret.items()}}
    (HERE/f'encoder-rotation-pixels-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,physical['single'],physical['damped'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
