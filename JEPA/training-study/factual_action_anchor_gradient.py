"""Exact bias and variance of one-label training gradients for a physical action menu."""
import json
import sys

import torch
from torch.nn.functional import pad

from action_moment import collect
from method_pilot import HERE,model_for
from trace_offset import test_sets


@torch.no_grad()
def measure(model,bank):
    ids,h,pre,cmd,y,_=bank
    n,k=cmd.shape[:2]
    prev=model.action_encoder(pre)
    mid=model.predict(h[:,:2],prev)[:,-1]
    ctx=h[:,:2].repeat_interleave(k,0)
    u=model.action_encoder(torch.cat((pre.repeat_interleave(k,0),cmd.flatten(0,1)[:,None]),1))
    def features(s):
        seq=torch.cat((ctx,s.repeat_interleave(k,0)[:,None]),1)
        return pad(collect(model,seq,u),(0,1),value=1.).reshape(n,k,-1)
    head=model.pred_proj.net[-1]
    w=torch.cat((head.weight,head.bias[:,None]),1).double().T
    feat=features(mid)
    p,z=feat@w,features(h[:,2])@w
    r=p-y
    ch=p-z
    fraction=((r*ch).sum(-1)/ch.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
    truth=feat.transpose(1,2)@r/k
    tnorm=truth.square().sum((1,2))
    phi_norm=feat.square().sum(-1)
    all_t=feat@truth
    all_pair=feat@feat.transpose(1,2)
    full_norm=phi_norm*r.square().sum(-1)
    full_dot=(r*all_t).sum(-1)
    ordinary=(full_norm-2*full_dot+tnorm[:,None]).mean(1)
    out={}
    for arm in ('fitted','wrong_start','predicted','observed','two_real'):
        square=torch.zeros(n,dtype=torch.double)
        ave=torch.zeros_like(r)
        for a in range(k):
            if arm=='two_real':
                rb=r
            else:
                if arm=='predicted':
                    v=p
                elif arm=='observed':
                    v=z
                else:
                    frac=fraction[:,a,None]
                    if arm=='wrong_start':
                        frac=frac.roll(1,0)
                    v=features(mid+frac.to(mid)*(h[:,2]-mid))@w
                rb=p-(y[:,a:a+1]+v-v[:,a:a+1])
            keep=torch.arange(k)!=a
            rb_norm=rb.square().sum(-1)*phi_norm
            cross=(rb*r[:,a:a+1]).sum(-1)*all_pair[:,a]
            score=.25*(full_norm[:,a:a+1]+rb_norm+2*cross)+tnorm[:,None]-full_dot[:,a:a+1]-(rb*all_t).sum(-1)
            square+=score[:,keep].mean(1)/k
            ave[:,keep]+=rb[:,keep]/(k-1)
        bias=.5*feat.transpose(1,2)@(ave-r)/k
        bias_norm=bias.square().sum((1,2))
        cross=(bias.sum(0).square().sum()-bias_norm.sum())/(n*(n-1))
        def value(batch):
            return float(100*(1-(square.mean()+(batch-1)*cross)/ordinary.mean()))
        if arm=='two_real':
            torch.testing.assert_close(bias_norm,torch.zeros_like(bias_norm),rtol=0,atol=1e-12)
            torch.testing.assert_close(square,ordinary*(k-2)/(2*(k-1)),rtol=1e-9,atol=1e-8)
        out[arm]={'gradient_mse_reduction':{b:value(b) for b in (1,16,32)},
                  'single_mse':square.tolist(),'mean_bias_sq':float(bias.mean(0).square().sum()),
                  'ordinary_single_mse':ordinary.tolist()}
    return {'ids':ids,'actions':k,'result':out}


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        sets=test_sets(task,set())
        model=model_for(task,sets['shared'][3].shape[-1]//5).eval().requires_grad_(False)
        out={tag:measure(model,sets[tag]) for tag in ('shared','natural')}
        (HERE/f'factual-action-anchor-gradient-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,{arm:v['gradient_mse_reduction'][16] for arm,v in out['shared']['result'].items()},flush=True)
