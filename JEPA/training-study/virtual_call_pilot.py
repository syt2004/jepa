"""Short pixel pilot. Modify only the shared final affine layer's two-step gradient."""
import json
import sys

import torch

from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE
from protected_pixels import SIGReg,images,make_model,resize
from turn_credit import held_forecast
from virtual_calls import augment,transfer_mix


def features(model,context,controls):
    x=model.predictor(context,controls)[:,-1]
    return model.pred_proj.net[:-1](x)


@torch.no_grad()
def merge(model,z,u,f,k,p,q,mode):
    head=model.pred_proj.net[-1]
    fw,fr=augment(f.detach()),augment(k.detach())
    writer=p.grad.T@fw
    reader=q.grad.T@fr
    difference=writer-reader
    dm=fw@difference.T
    dq=fr@difference.T
    # One finite-difference forward for the indirect endpoint response. Size is relative
    # to the logged middle error, to keep the probe small in the model's own units.
    rms=lambda x:x.square().mean().sqrt().clamp_min(1e-12)
    size=.01*rms(p-z[:,2])/rms(dm)
    moved=p+size*dm
    next_q=head(features(model,torch.cat((z[:,:2],moved[:,None]),1),u))
    a=(next_q-q)/size
    alpha=((a.square().sum()-dq.square().sum())/(a+dq).square().sum().clamp_min(1e-24)).clamp(-1,1)
    if mode=='reverse':
        alpha=-alpha
    elif mode=='reader':
        alpha=-torch.ones_like(alpha)
    if mode!='two_step':
        head.weight.grad.add_(difference[:,:-1],alpha=float(alpha))
        head.bias.grad.add_(difference[:,-1],alpha=float(alpha))
    return float(alpha)


@torch.no_grad()
def transfer(model,z,u,f,k,p,q,mode):
    head=model.pred_proj.net[-1]
    f,k=augment(f.detach()),augment(k.detach())
    folds=(torch.arange(len(p),device=p.device).reshape(2,-1))
    correction=torch.zeros_like(torch.cat((head.weight,head.bias[:,None]),1))
    coefficients=[]
    for fit,held in ((folds[0],folds[1]),(folds[1],folds[0])):
        writer=p.grad[fit].T@f[fit]
        reader=q.grad[fit].T@k[fit]
        directions=torch.stack((writer,reader))
        dm=torch.einsum('bi,roi->bro',f[held],directions)
        direct=torch.einsum('bi,roi->bro',k[held],directions)
        scale=.01*(p[held]-z[held,2]).square().mean().sqrt().clamp_min(1e-12)
        amount=scale/dm.square().mean((0,2)).clamp_min(1e-24).sqrt()
        moved=p[held,None]+amount[None,:,None]*dm
        history=torch.cat((z[held,:2].repeat_interleave(2,0),moved.reshape(-1,1,p.shape[-1])),1)
        next_q=head(features(model,history,u[held].repeat_interleave(2,0))).reshape_as(dm)
        response=(next_q-q[held,None])/amount[None,:,None]+direct
        y=z[held,3]
        if mode=='wrong':
            y=y.roll(1,0)
        # p.grad and q.grad are loss-increasing derivatives. The optimizer subtracts them.
        alpha=2*transfer_mix(-response[:,0].double(),-response[:,1].double(),(y-q[held]).double())-1
        correction+=alpha*(writer-reader)
        coefficients.append(alpha)
    head.weight.grad+=correction[:,:-1]
    head.bias.grad+=correction[:,-1]
    return sum(coefficients)/2


def run(task,check_transfer=False):
    px,raw,ids,held,bank=prepare(task)
    x=resize(px)
    del px
    seeds=(2017,5483,7907,9587)
    arms={mode:[] for mode in ('two_step','merged','reverse','reader')}
    if check_transfer:
        arms={mode:[] for mode in ('transfer','wrong')}
    for seed in seeds:
        for mode in arms:
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed+73)
            model=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            coefficients=[]
            for j in range(48):
                model.train()
                idx=torch.randperm(64,generator=rng)[:16]
                t=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                torch.manual_seed(seed*139+j)
                z=model.encode({'pixels':images(x[idx[:,None],t])})['emb']
                u=model.action_encoder(raw[idx[:,None],t[:,:3]])
                teacher=model.predict(z[:,:3],u)
                loss=(teacher-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                model.pred_proj.eval()
                head=model.pred_proj.net[-1]
                f=features(model,z[:,:2],u[:,:2])
                p=head(f)
                k=features(model,torch.cat((z[:,:2],p[:,None]),1),u)
                q=head(k)
                p.retain_grad()
                q.retain_grad()
                loss=loss+(q-z[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                edit=transfer if check_transfer else merge
                coefficients.append(edit(model,z,u,f,k,p,q,mode))
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            arms[mode].append(dict(physical=assess(model,bank),
                                   forecast=held_forecast(model,x[64:],raw[64:]),alpha=coefficients))
        print(task,seed,flush=True)
    out=dict(train=ids[:64].tolist(),forecast=ids[64:].tolist(),physical=held.tolist(),seeds=seeds,
             steps=48,runs=arms)
    stem='virtual-call-descent-pixels' if check_transfer else 'virtual-call-pixels'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--transfer' in sys.argv[2:])
