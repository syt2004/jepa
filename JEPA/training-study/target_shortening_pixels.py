"""Short pixel training with paired endpoint routing and controls at fixed forward prediction."""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from channel_reference import evaluate,prepare
from dropout_credit_pixels import setup
from method_pilot import HERE,SEEDS
from prefix_news_probe import ratios
from protected_pixels import images,resize,SIGReg
from target_shortening import routed_loss


def run(task):
    px,u,ids,test,bank = prepare(task)
    x = resize(px[:64])
    del px
    ref = json.loads((HERE/f'dropout-credit-pixels-{task}.json').read_bytes())
    assert ref['train_ids']==ids[:64].tolist() and ref['test_ids']==test.tolist() and ref['seeds']==list(SEEDS)
    scores = {k:ref['per_seed_counts'][k] for k in ('single','two_step')}
    for seed in SEEDS:
        for mode in ('protected','shuffled','stop'):
            torch.manual_seed(seed)
            m = setup(u.shape[-1])
            opt = torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg = SIGReg(num_proj=128)
            rng = torch.Generator().manual_seed(seed+791)
            for j in range(72):
                ix = torch.randperm(64,generator=rng)[:12]
                tt = torch.randint(3,(12,1),generator=rng)+torch.arange(4)
                m.train()
                torch.manual_seed(50177*seed+j)
                out = m.encode({'pixels':images(x[ix[:,None],tt]),'action':u[ix[:,None],tt[:,:3]]})
                z = out['emb']
                h,y = z[:,:3],z[:,1:]
                p = m.predict(h,out['act_emb'])
                loss = (p-y.detach()).square().mean() if mode=='stop' else routed_loss(p,h,y,mode)
                torch.testing.assert_close(loss.detach(),(p-y).square().mean().detach())
                torch.manual_seed(seed*139+j)
                objective = loss+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            scores.setdefault(mode,[]).append(evaluate(m,bank))
    regrets = {k:np.mean([r['regret'] for r in rows],0) for k,rows in scores.items()}
    out = {'train_ids':ids[:64].tolist(),'test_ids':test.tolist(),'seeds':list(SEEDS),'steps':72,
           'counts':scores,'physical':{k:summarize(scores,k)['protected'] for k in scores},
           'regret_saved_pct':{k:ratios(100*(v-regrets['protected']),v) for k,v in regrets.items()}}
    (HERE/f'target-shortening-pixels-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['physical']['single'],out['physical']['shuffled'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
