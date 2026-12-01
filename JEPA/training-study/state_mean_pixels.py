"""Change a single block's centering direction and compare with moving the whole stack together."""
import json
import sys

import torch
from torch import nn

from action_plane_summary import summarize
from channel_reference import evaluate, prepare
from dropout_credit_pixels import setup
from method_pilot import HERE, SEEDS
from protected_pixels import images, resize, SIGReg


class SignedBlock(nn.Module):
    def __init__(self,inner,sign):
        super().__init__()
        self.inner = inner
        self.register_buffer('sign',sign)

    def forward(self,x,c):
        return self.sign*self.inner(self.sign*x,c)


class SignedNorm(nn.Module):
    def __init__(self,inner,sign):
        super().__init__()
        self.inner = inner
        self.register_buffer('sign',sign)

    def forward(self,x):
        return self.sign*self.inner(self.sign*x)


class FinalRMS(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.eps = original.eps

    def forward(self,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.weight+self.bias


def discard_mean(module,args):
    state,action = args
    return state-state.mean(-1,keepdim=True),action


def configure(model,mode):
    transformer = model.predictor.transformer
    dim = model.predictor.pos_embedding.shape[-1]
    sign = torch.ones(dim)
    sign[1::2] = -1
    if mode=='ordinary':
        return
    if mode in ('rms','rms_blind'):
        transformer.norm = FinalRMS(transformer.norm)
        if mode=='rms_blind':
            model.predictor.register_forward_pre_hook(discard_mean)
        return
    indices = [0] if mode=='different' else range(len(transformer.layers))
    for i in indices:
        transformer.layers[i] = SignedBlock(transformer.layers[i],sign)
    if mode=='shared':
        transformer.norm = SignedNorm(transformer.norm,sign)


@torch.no_grad()
def sensitivity(model,x,u):
    model.eval()
    z = model.encode({'pixels':images(x[:16,:3])})['emb']
    a = model.action_encoder(u[:16,:3])
    p = model.predict(z,a)
    gen = torch.Generator().manual_seed(8179)
    shifts = torch.randn((*z.shape[:2],1),generator=gen)*z.std()
    v = torch.ones(z.shape[-1])
    v[1::2] = -1
    r = torch.randn(z.shape[-1],generator=gen)
    r = r/r.square().mean().sqrt()
    baseline = (model.predict(z+shifts*r,a)-p).norm()
    return [float((model.predict(z+shifts*axis,a)-p).norm()/baseline) for axis in (torch.ones_like(v),v)]


def run(task,strong):
    pixels,u,ids,test,bank = prepare(task)
    x = resize(pixels[:64])
    del pixels
    scores,measurements = {},{}
    for seed in SEEDS:
        modes = ('rms','rms_blind') if strong else ('ordinary','different','shared')
        for mode in modes:
            torch.manual_seed(seed)
            model = setup(u.shape[-1])
            configure(model,mode)
            opt = torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            reg = SIGReg(num_proj=128)
            gen = torch.Generator().manual_seed(seed+791)
            for j in range(72):
                ix = torch.randperm(64,generator=gen)[:12]
                positions = torch.randint(3,(12,1),generator=gen)+torch.arange(4)
                model.train()
                torch.manual_seed(50177*seed+j)
                obs = model.encode({'pixels':images(x[ix[:,None],positions]),'action':u[ix[:,None],positions[:,:3]]})
                z = obs['emb']
                p = model.predict(z[:,:3],obs['act_emb'])
                torch.manual_seed(seed*139+j)
                objective = (p-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            scores.setdefault(mode,[]).append(evaluate(model,bank))
            pair = sensitivity(model,x,u)
            if mode in ('ordinary','shared','rms_blind'):
                assert pair[1 if mode=='shared' else 0] < 1e-3
            measurements.setdefault(mode,[]).append(pair)
    if strong:
        previous = json.loads((HERE/f'state-mean-pixels-{task}.json').read_bytes())
        ordinary_two = json.loads((HERE/f'dropout-credit-pixels-{task}.json').read_bytes())
        assert previous['train_ids']==ids[:64].tolist()==ordinary_two['train_ids']
        assert previous['test_ids']==test.tolist()==ordinary_two['test_ids']
        assert previous['counts']['ordinary']==ordinary_two['per_seed_counts']['single']
        scores['ordinary'] = previous['counts']['ordinary']
        scores['two_step'] = ordinary_two['per_seed_counts']['two_step']
    proposal = 'rms' if strong else 'different'
    out = {'train_ids':ids[:64].tolist(),'test_ids':test.tolist(),'seed':list(SEEDS),'steps':72,
           'responses':measurements,'counts':scores,
           'physical':{k:summarize(scores,k)[proposal] for k in scores}}
    prefix = 'state-mean-rms' if strong else 'state-mean-pixels'
    (HERE/f'{prefix}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['physical'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in (v for v in sys.argv[1:] if v!='--strong'):
        run(task,'--strong' in sys.argv)
