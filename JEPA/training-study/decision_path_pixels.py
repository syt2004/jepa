"""A factual endpoint can reweight its two-step training loss without observing the rival."""
import json
import sys

import torch

from channel_reference import prepare
from decision_path import weights
from elapsed_action_pilot import assess
from method_pilot import HERE
from protected_pixels import SIGReg,images,make_model,resize
from turn_credit import held_forecast


def run(task,rank=False):
    px,raw,ids,held,bank=prepare(task)
    x=resize(px)
    del px
    seeds=(3571,5227,6857,9677)
    arms={mode:[] for mode in ('two_step','boundary','shuffled','switch')}
    if rank:
        from decision_rank_witness import reference_choice
        arms={mode:[] for mode in ('rank','rank_shuffle')}
    pair=torch.arange(16)^1
    idx=torch.arange(16)
    other=idx.expand(16,-1)[(idx[:,None]!=idx)&(pair[:,None]!=idx)].reshape(16,-1)
    for seed in seeds:
        for mode in arms:
            torch.manual_seed(seed)
            gen=torch.Generator().manual_seed(seed+251)
            m=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            log=[]
            for j in range(48):
                ii=torch.randperm(64,generator=gen)[:16]
                ti=torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                torch.manual_seed(seed*293+j)
                m.train()
                z=m.encode({'pixels':images(x[ii[:,None],ti])})['emb']
                u=m.action_encoder(raw[ii[:,None],ti[:,:3]])
                p=m.predict(z[:,:3],u)
                loss=(p-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                m.pred_proj.eval()
                mid=m.predict(z[:,:2],u[:,:2])[:,-1:]
                history=torch.cat((z[:,:2],mid),1)
                q=m.predict(history,u)[:,-1]
                with torch.no_grad():
                    alt=torch.cat((u[:,:2],u[pair,2:3]),1)
                    rival=m.predict(history,alt)[:,-1]
                    w,f=weights(q,z[:,3],rival,z[other,3])
                    if rank:
                        w,f=reference_choice(q,z[:,3],rival,z[:,3],other,other)
                    if mode=='switch':
                        w=f
                    if mode in ('shuffled','rank_shuffle'):
                        w=w.roll(2)
                    log.append([float(f.mean()),float(w.square().sum()/(w.sum().square().clamp_min(1e-12)))])
                    if mode=='two_step' or w.sum()==0:
                        w=torch.ones_like(w)
                    else:
                        w=w/w.mean()
                loss=loss+((q-z[:,3]).square().mean(-1)*w).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            arms[mode].append(dict(physical=assess(m,bank),forecast=held_forecast(m,x[64:],raw[64:]),log=log))
        print(task,seed,flush=True)
    out=dict(seeds=seeds,train=ids[:64].tolist(),physical=held.tolist(),forecast=ids[64:].tolist(),runs=arms)
    stem='rank-witness-pixels' if rank else 'decision-path-pixels'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--rank' in sys.argv[2:])
