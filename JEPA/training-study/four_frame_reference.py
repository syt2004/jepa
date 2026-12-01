"""Use exactly the four image frames and three recorded control chunks in the native loader."""
import json
import sys

import numpy as np
import torch

from bracket_actions import bracket
from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE
from protected_pixels import images, make_model, resize, SIGReg


def auxiliary(model,z,u,mode):
    batch=len(z)
    args=torch.cat((u[:,None,:1].expand(-1,3,-1,-1),u[:,:3,None]),2).flatten(0,1)
    common=model.predict(z[:,:2].repeat_interleave(3,0),args)[:,-1].reshape(batch,3,-1)
    p=bracket(common)
    with torch.no_grad():
        raw=bracket(z[:,1:4]-z[:,:3])
        if mode=='raw':
            target=raw
        else:
            first=model.predict(z[:,:1],u[:,1:2])[:,-1]
            last=model.predict(z[:,:3],torch.cat((u[:,:2],u[:,1:2]),1))[:,-1]
            reference=torch.stack((first,common[:,1],last),1)
            target=bracket(z[:,1:4]-reference)
            if mode=='foreign':
                target=raw-(raw-target).roll(1,0)
    return (p-target).square().mean()


def run(task):
    from action_frame_coordinates import run as render
    px,raw,ids,initial,first_bank=prepare(task)
    x=resize(px[:64])
    del px
    held,first,_,goals,cmd,dist=render(task,True,set(ids)|set(initial),return_images=True)
    cmd=torch.from_numpy(cmd)
    torch.testing.assert_close(cmd[:,:,0],cmd[:,:1,0].expand_as(cmd[:,:,0]))
    torch.testing.assert_close(cmd[:,:,1],cmd[:1,:,1].expand_as(cmd[:,:,1]))
    second_bank=(resize(torch.from_numpy(first)[:,None]),cmd[:,0,:1],cmd[0,:,1],
                 resize(torch.from_numpy(goals)),torch.from_numpy(dist))
    del goals,first
    assert set(held).isdisjoint(initial) and (set(held)|set(initial)).isdisjoint(ids[:64])
    seeds=(137,881,2143,3389,4517,5701)
    modes=('ordinary','raw','reference','foreign')
    out=dict(train=ids[:64].tolist(),seeds=seeds,first=initial.tolist(),second=list(held),
             steps=48,runs={m:[] for m in modes})
    for seed in seeds:
        gen=torch.Generator().manual_seed(seed+95)
        batches=[(torch.randperm(64,generator=gen)[:16],torch.randint(3,(16,1),generator=gen)+torch.arange(4))
                 for _ in range(48)]
        for mode in modes:
            torch.manual_seed(seed)
            model=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j,(ii,t) in enumerate(batches):
                torch.manual_seed(seed*379+j)
                model.train()
                z=model.encode({'pixels':images(x[ii[:,None],t])})['emb']
                u=model.action_encoder(raw[ii[:,None],t[:,:3]])
                one=model.predict(z[:,:3],u)
                loss=(one-z[:,1:4]).square().mean()+.09*reg(z.transpose(0,1))
                model.pred_proj.eval()
                mid=model.predict(z[:,:2],u[:,:2])[:,-1:]
                end=model.predict(torch.cat((z[:,:2],mid),1),u)[:,-1]
                loss=loss+(end-z[:,3]).square().mean()
                if mode!='ordinary':
                    loss=loss+auxiliary(model,z,u,mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            out['runs'][mode].append(dict(first=assess(model,first_bank),second=assess(model,second_bank)))
        print(task,seed,flush=True)
    (HERE/f'four-frame-reference-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
