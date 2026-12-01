"""Test whether a short pixel training pilot responds to correct trajectory/action assignment."""
import json
import sys

import torch

from channel_reference import evaluate, prepare
from dropout_credit_pixels import setup, objective
from method_pilot import HERE
from protected_pixels import images, resize, SIGReg
from target_shortening_replication import SEEDS, compare


def run(task):
    px,actions,ids,test,bank = prepare(task)
    x = resize(px[:64])
    del px
    baseline = json.loads((HERE/f'endpoint-credit-{task}.json').read_bytes())
    assert (baseline['train_ids'],baseline['test_ids'],baseline['seeds']) == (ids[:64].tolist(),test.tolist(),list(SEEDS))
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = setup(actions.shape[-1])
        opt = torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
        reg = SIGReg(num_proj=128)
        gen = torch.Generator().manual_seed(seed+791)
        for j in range(72):
            ix = torch.randperm(64,generator=gen)[:12]
            t = torch.randint(3,(12,1),generator=gen) + torch.arange(4)
            m.train()
            torch.manual_seed(50177*seed+j)
            a = actions[ix[:,None],t[:,:3]]
            out = m.encode({'pixels':images(x[ix[:,None],t]), 'action':a.roll(1,0)})
            risk = objective(m,out['emb'],out['act_emb'],'two_step')
            torch.manual_seed(seed*139+j)
            loss = risk+.09*reg(out['emb'].transpose(0,1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        rows.append(evaluate(m,bank))
    score = compare({'protected':baseline['counts']['two_step'],'misassigned':rows},'misassigned')
    result = {'train_ids':ids[:64].tolist(),'test_ids':test.tolist(),'steps':72,'seeds':SEEDS,
              'shuffled':rows,'correct_pairing_over_shuffled':score}
    (HERE/f'action-pairing-control-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,score,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
