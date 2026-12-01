"""Only use the rival target for readout motion left unspecified by all factual endpoints."""
import json
import sys

import torch

from channel_reference import prepare
from elapsed_action_pilot import assess
from history_response_pixels import transported
from method_pilot import HERE
from protected_pixels import SIGReg,images,make_model,resize
from turn_credit import held_forecast


def augmented(f):
    return torch.cat((f,torch.ones_like(f[:,:1])),1).double()


@torch.no_grad()
def condition(layer,start,fa,fb,residual,move,optimal):
    now=torch.cat((layer.weight,layer.bias[:,None]),1).double()
    step=now-start
    # Remove the span of every factual row without building a feature-space projector.
    _,s,right=torch.linalg.svd(fa,full_matrices=False)
    right=right[s>s.max()*1e-7]
    free=fb-(fb@right.T)@right
    factual_step=fa@step.T
    fraction=((factual_step*residual).sum()/residual.square().sum().clamp_min(1e-20)).clamp(0,1)
    wanted=fraction*move-fb@step.T
    # Direct SVD retains the row span of free, including when it is rank-deficient.
    left,values,vectors=torch.linalg.svd(free,full_matrices=False)
    keep=values>max(1e-7*s.max(),1e-6*values.max())
    singular=values[keep]
    projected=left[:,keep].T@wanted
    penalty=0.
    if optimal and len(singular):
        energy=projected.square().sum(1)
        radius=float(step.norm())
        if radius>0 and (energy/singular.square()).sum()>radius**2:
            lo,hi=0.,float((energy*singular.square()).sum().sqrt()/radius)
            for _ in range(48):
                trial=(lo+hi)/2
                norm_sq=(energy*(singular/(singular.square()+trial)).square()).sum()
                if norm_sq>radius**2:
                    lo=trial
                else:
                    hi=trial
            penalty=hi
    add=(projected.T*(singular/(singular.square()+penalty)))@vectors[keep]
    add=add-(add@right.T)@right
    add*= (step.norm()/add.norm().clamp_min(1e-20)).clamp(max=1)
    if fraction==0:
        add.zero_()
    leak=(fa@add.T).norm()/factual_step.norm().clamp_min(1e-15)
    assert leak<1e-4 and add.norm()<=step.norm()+1e-10, (float(leak),float(add.norm()),float(step.norm()))
    layer.weight.add_(add[:,:-1].to(layer.weight))
    layer.bias.add_(add[:,-1].to(layer.bias))
    denom=factual_step.norm().clamp_min(1e-15)
    bound=values.max()*step.norm()/denom
    effect=(free@add.T).norm()/denom
    assert effect<=bound+1e-9
    return [float(fraction),float(leak),float(effect),float(bound)]


def run(task,optimal=False):
    px,raw,ids,held,bank=prepare(task)
    x=resize(px)
    del px
    seeds=(3571,5227,6857,9677)
    runs={mode:[] for mode in ('shared','carry','zero')}
    pair=torch.arange(16)^1
    for seed in seeds:
        for mode,rows in runs.items():
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed+251)
            m=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            layer=m.pred_proj.net[-1]
            log=[]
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
                feats=[]
                hook=layer.register_forward_pre_hook(lambda mod,args:feats.append(args[0].detach()))
                try:
                    q=m.predict(ctx,u)[:,-1]
                    with torch.no_grad():
                        alt=torch.cat((u[:,:2],u[pair,2:3]),1)
                        rival=m.predict(ctx,alt)[:,-1]
                finally:
                    hook.remove()
                fa,fb=[augmented(f.reshape(len(z),3,-1)[:,-1]) for f in feats]
                start=torch.cat((layer.weight,layer.bias[:,None]),1).detach().double()
                torch.testing.assert_close((fa@start.T).float(),q.detach(),atol=1e-6,rtol=1e-5)
                torch.testing.assert_close((fb@start.T).float(),rival,atol=1e-6,rtol=1e-5)
                residual=(z[:,3]-q).detach()
                move=residual
                if mode=='shared':
                    move=transported(m,z,u,alt,mid,residual,mode)
                elif mode=='zero':
                    move=torch.zeros_like(residual)
                loss=loss+(q-z[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                log.append(condition(layer,start,fa,fb,residual.double(),move.double(),optimal))
            rows.append(dict(physical=assess(m,bank),forecast=held_forecast(m,x[64:],raw[64:]),log=log))
        print(task,seed,flush=True)
    result=dict(train=ids[:64].tolist(),forecast=ids[64:].tolist(),physical=held.tolist(),seeds=seeds,runs=runs)
    stem='conditional-readout-optimal' if optimal else 'conditional-readout-pixels'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--optimal' in sys.argv[2:])
