"""Train one rival action per logged window, with paired response and correspondence controls."""
import json
import sys

import torch

from channel_reference import prepare
from elapsed_action_pilot import assess
from history_response import coefficients
from method_pilot import HERE
from protected_pixels import SIGReg,images,make_model,resize
from turn_credit import held_forecast


@torch.no_grad()
def transported(m,z,u,alt,mid,factual,mode):
    error=z[:,2]-mid
    _,scales,axes=torch.linalg.svd(error.double(),full_matrices=False)
    axes=(axes[:8]*scales[:8,None]/len(error)**.5).float()
    noise=(m.predict(z[:,:3],u)[:,-1]-z[:,3]).square().mean().clamp_min(1e-12)
    rank=len(axes)
    probes=torch.cat((axes,-axes))
    states=mid[:,None]+probes[None]
    contexts=torch.cat((z[:,None,:2].expand(-1,2*rank,-1,-1),states[:,:,None]),2).flatten(0,1)
    def responses(action):
        acts=action.repeat_interleave(2*rank,0)
        pred=m.predict(contexts,acts)[:,-1].reshape(len(z),2*rank,-1)
        plus,minus=pred.chunk(2,1)
        return ((plus-minus)/2).double()
    actual,basis=responses(u),responses(alt)
    w=coefficients(actual,factual.double(),noise)
    if mode=='wrong':
        basis=basis.roll(1,1)
    elif mode=='same_action':
        basis=actual
    return (w[:,:,None]*basis).sum(1).float()


def run(task,control_only=False):
    px,raw,ids,held,bank=prepare(task)
    x=resize(px)
    del px
    seeds=(3571,5227,6857,9677)
    pair=torch.arange(16)^1
    runs={mode:[] for mode in (('same_action',) if control_only else ('shared','wrong','carry','two_step'))}
    for seed in seeds:
        for mode,rows in runs.items():
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed+251)
            m=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j in range(48):
                ii=torch.randperm(64,generator=rng)[:16]
                ti=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                torch.manual_seed(seed*293+j)
                m.train()
                z=m.encode({'pixels':images(x[ii[:,None],ti])})['emb']
                u=m.action_encoder(raw[ii[:,None],ti[:,:3]])
                p=m.predict(z[:,:3],u)
                loss=(p-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                m.pred_proj.eval()
                mid=m.predict(z[:,:2],u[:,:2])[:,-1]
                ctx=torch.cat((z[:,:2],mid[:,None]),1)
                q=m.predict(ctx,u)[:,-1]
                loss=loss+(q-z[:,3]).square().mean()
                if mode!='two_step':
                    alt=torch.cat((u[:,:2],u[pair,2:3]),1)
                    rival=m.predict(ctx,alt)[:,-1]
                    factual=(z[:,3]-q).detach()
                    move=factual if mode=='carry' else transported(m,z,u,alt,mid,factual,mode)
                    loss=loss+(rival-(rival.detach()+move)).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            rows.append(dict(physical=assess(m,bank),forecast=held_forecast(m,x[64:],raw[64:])))
        print(task,seed,flush=True)
    result=dict(train=ids[:64].tolist(),forecast=ids[64:].tolist(),physical=held.tolist(),seeds=seeds,runs=runs)
    stem='history-response-control' if control_only else 'history-response-pixels'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--control' in sys.argv[2:])
