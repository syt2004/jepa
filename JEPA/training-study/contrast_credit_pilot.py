"""Replace one orthogonal channel of the native four-frame regression gradient."""
import json
import sys

import numpy as np
import torch

from action_frame_coordinates import run as render
from bracket_actions import bracket
from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE,ROOT
from protected_pixels import images,make_model,resize,SIGReg


def redirected(model,z,u,factual,one,mode,verify=False):
    args=torch.cat((u[:,None,:1].expand(-1,3,-1,-1),u[:,:,None]),dim=2).flatten(0,1)
    tokens=model.predictor(z[:,:2].repeat_interleave(3,0),args)[:,-1]
    linear,norm,act,head=model.pred_proj.net
    base=linear(factual.flatten(0,1))
    var,mu=torch.var_mean(base,0,unbiased=False)
    def project(h):
        return head(act((linear(h)-mu)*torch.rsqrt(var+norm.eps)*norm.weight+norm.bias))
    common=project(tokens).reshape_as(one)
    contrast=bracket(one)
    error=bracket(one-z[:,1:]).detach()
    across=bracket(common)
    if verify:
        torch.testing.assert_close(project(factual),one,atol=2e-4,rtol=1e-3)
        torch.testing.assert_close(common[:,1],one[:,1],atol=2e-4,rtol=1e-3)
        residual=one-z[:,1:]
        w=one.new_tensor([-.5,1.,-.5])
        rest=residual-w[None,:,None]*error[:,None]/1.5
        torch.testing.assert_close(residual.square().mean(),rest.square().mean()+error.square().mean()/4.5)
    transferred=error.roll(1,0) if mode=='foreign' else error
    extra=(-(contrast-contrast.detach())*error).mean()
    if mode!='erase':
        extra=extra+((across-across.detach())*transferred).mean()
    return (2/4.5)*extra


def run(task):
    px,raw,ids,held,first_bank=prepare(task)
    pixels=resize(px[:64])
    del px
    prior=json.loads((HERE/f'bracket-repeat-{task}.json').read_bytes())
    blocked=set(ids)|set(held)|set(prior['held'])
    chosen,start,_,goals,commands,dist=render(task,True,blocked,return_images=True,
            replay_source=ROOT/'timing'/task/'observations.npz',menu_seed=72136)
    assert not set(chosen)&blocked and len(set(chosen))==len(chosen)
    commands=torch.from_numpy(commands)
    torch.testing.assert_close(commands[:,:,0],commands[:,:1,0].expand_as(commands[:,:,0]))
    torch.testing.assert_close(commands[:,:,1],commands[:1,:,1].expand_as(commands[:,:,1]))
    test=(resize(torch.from_numpy(start)[:,None]),commands[:,0,:1],commands[0,:,1],
          resize(torch.from_numpy(goals)),torch.from_numpy(dist))
    del start,goals
    seeds=(593,1153,2381,4051)
    methods=('ordinary','two_step','route','erase','foreign')
    results={k:[] for k in methods}
    for seed in seeds:
        rng=torch.Generator().manual_seed(seed+95)
        batches=[(torch.randperm(64,generator=rng)[:16],torch.randint(3,(16,1),generator=rng)+torch.arange(4))
                 for _ in range(48)]
        for method in methods:
            torch.manual_seed(seed)
            m=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j,(ii,t) in enumerate(batches):
                torch.manual_seed(seed*379+j)
                m.train()
                z=m.encode({'pixels':images(pixels[ii[:,None],t])})['emb']
                u=m.action_encoder(raw[ii[:,None],t[:,:3]])
                factual=m.predictor(z[:,:3],u)
                one=m.pred_proj(factual.flatten(0,1)).reshape_as(factual)
                loss=(one-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                if method=='two_step':
                    m.pred_proj.eval()
                    mid=m.predict(z[:,:2],u[:,:2])[:,-1:]
                    end=m.predict(torch.cat((z[:,:2],mid),1),u)[:,-1]
                    loss=loss+(end-z[:,3]).square().mean()
                elif method!='ordinary':
                    loss=loss+redirected(m,z,u,factual,one,method,j==0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            results[method].append(dict(first=assess(m,first_bank),new=assess(m,test)))
        print(task,seed,flush=True)
    out=dict(train=ids[:64].tolist(),first=held.tolist(),new=list(chosen),seeds=seeds,
             menu_seed=72136,steps=48,diameter=dist.max(axis=(1,2)).tolist(),runs=results)
    (HERE/f'contrast-credit-pixels-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
