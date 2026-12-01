"""Learn the timing of motion inside a logged five-command block with one interior observation."""
import json
import sys

import numpy as np
import torch

from elapsed_action_pilot import assess
from method_pilot import HERE,ROOT
from data import read
from protected_pixels import images,resize,make_model,SIGReg


def prepare(task):
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        held=f['ids'].tolist()
        bank=tuple(torch.from_numpy(f[k]) for k in ('h','pre','u','goal','physical'))
    blocked=set(held)
    if task=='reacher':
        with np.load(HERE/'reacher-appearance-field.npz') as f:
            blocked.update(f['fit'].tolist())
    def choose(lengths):
        gen=np.random.default_rng(21637)
        good=np.flatnonzero(lengths>=26)
        groups=good//101 if task=='pusht' else good
        values=gen.choice(sorted(set(groups)-blocked),88,replace=False)
        return np.array([gen.choice(good[groups==v]) for v in values])
    raw,u,_,_,episodes,indices,_=read(task,episode_selector=choose,episode_limit=320,pixel_offsets=np.arange(26))
    ids=episodes//101 if task=='pusht' else episodes
    assert len(set(ids))==len(ids)==88 and not set(ids)&blocked
    with np.load(ROOT/'prospective'/task/'observations.npz') as f:
        acts=torch.from_numpy(((u-f['mean'])/f['sd']).astype(np.float32)).reshape(88,5,-1)
    return resize(torch.from_numpy(raw)),acts,ids,indices,held,bank


def partial(m,ctx,u,k,clock,swap=False):
    raw=u[:,-1].unflatten(1,(5,-1))
    keep=torch.arange(5)[None,:]<k[:,None]
    if swap:
        raw=raw.roll(1,0)
    encoder=m.action_encoder
    # At k=5 the clock offset vanishes and this equals the ordinary LeWM read.
    first=encoder.patch_embed((raw*keep[:,:,None]).flatten(1)[:,:,None]).transpose(1,2)
    final=encoder.embed(first+(1-k.float()/5)[:,None,None]*clock)
    prefix=encoder(u[:,:2])
    return m.predict(ctx,torch.cat((prefix,final),1))[:,-1]


def evaluate_reversal(model,bank):
    h,pre,opts,goals,_,physical=bank
    def encode(px):
        return torch.cat([model.encode({'pixels':images(v[:,None])})['emb'][:,0]
                          for v in px.flatten(0,1).split(32)]).reshape(*px.shape[:2],-1)
    z,y=encode(h),encode(goals)
    n,k=y.shape[:2]
    mid=model.predict(z,model.action_encoder(pre))[:,-1:]
    ctx=torch.cat((z,mid),1).repeat_interleave(k,0)
    u=torch.cat((pre.repeat_interleave(k,0),opts.repeat(n,1)[:,None]),1)
    p=model.predict(ctx,model.action_encoder(u))[:,-1].reshape(n,6,4,-1)
    y=y.reshape_as(p)
    out={}
    for a,label in [(0,'clock'),(2,'cancelled')]:
        good=physical[:,np.arange(6)*4+a,np.arange(6)*4+a+1]>.01
        sign=((p[:,:,a]-p[:,:,a+1])*(y[:,:,a]-y[:,:,a+1])).sum(-1).sign().numpy()
        out[label]=dict(correct=((1+sign)/2*good).sum(1).tolist(),count=good.sum(1).tolist())
    return out


def run(task,repeat=False):
    x,u,ids,indices,held,bank=prepare(task)
    seeds=(3571,5227,6857,9677)
    rows={key:[] for key in ('curve','point','wrong_controls','ordinary','linear_target')}
    if repeat:
        from action_frame_coordinates import run as replay
        from control_alias import commands
        items=replay(task,repeat=True,plane_experiment=True,order_experiment=True,order_pixels=True,
                     donor_offset=6,action_transform=commands)
        repeat_ids,_,hist,pre,opts,goal,state,physical=items
        assert repeat_ids==held
        reverse_bank=(hist,pre,opts,goal,state,physical)
        seeds=(3259,4517,7213)
        rows={key:[] for key in ('curve','point','ordinary','wrong_controls')}
    for seed in seeds:
        for mode,runs in rows.items():
            torch.manual_seed(seed)
            gen=torch.Generator().manual_seed(seed+251)
            m=make_model(u.shape[-1])
            clock=torch.nn.Parameter(torch.zeros(m.action_encoder.patch_embed.out_channels))
            opt=torch.optim.AdamW([*m.parameters(),clock],lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j in range(48):
                ii=torch.randperm(64,generator=gen)[:16]
                t=torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                k=torch.randint(1,5,(16,),generator=gen)
                ticks=5*t
                at=torch.cat((ticks,(ticks[:,2]+k)[:,None]),1)
                torch.manual_seed(seed*293+j)
                m.train()
                all_z=m.encode({'pixels':images(x[ii[:,None],at])})['emb']
                z,interior=all_z[:,:4],all_z[:,4]
                raw=u[ii[:,None],t[:,:3]]
                ac=m.action_encoder(raw)
                p=m.predict(z[:,:3],ac)
                loss=(p-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                m.pred_proj.eval()
                mid=m.predict(z[:,:2],ac[:,:2])[:,-1]
                ctx=torch.cat((z[:,:2],mid[:,None]),1)
                q=m.predict(ctx,ac)[:,-1]
                loss=loss+(q-z[:,3]).square().mean()
                stop=partial(m,ctx,raw,k,clock,swap=mode=='wrong_controls')
                weight=k[:,None]/5
                if mode=='point':
                    loss=loss+(stop-interior).square().mean()
                elif mode in ('curve','wrong_controls','linear_target'):
                    # Endpoint labels and the observed interior frame define one chord deviation.
                    pred=stop-(1-weight)*mid-weight*q
                    truth=interior-(1-weight)*z[:,2]-weight*z[:,3]
                    if mode=='linear_target':
                        truth=torch.zeros_like(truth)
                    loss=loss+(pred-truth).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*m.parameters(),clock],1.,error_if_nonfinite=True)
                opt.step()
            m.eval()
            with torch.no_grad():
                all_error=[]
                h=x[64:]
                for kk in (1,2,3,4,5):
                    z=m.encode({'pixels':images(h[:,[0,5,10,15,10+kk]])})['emb']
                    raw=u[64:,:3]
                    ac=m.action_encoder(raw)
                    mid=m.predict(z[:,:2],ac[:,:2])[:,-1]
                    ctx=torch.cat((z[:,:2],mid[:,None]),1)
                    end=m.predict(ctx,ac)[:,-1]
                    k=torch.full((len(h),),kk)
                    stop=partial(m,ctx,raw,k,clock)
                    if kk==5:
                        torch.testing.assert_close(stop,end,atol=2e-5,rtol=2e-5)
                        continue
                    e=z[:,4]-(1-kk/5)*z[:,2]-kk/5*z[:,3]
                    est=stop-(1-kk/5)*mid-kk/5*end
                    all_error.append(torch.stack([v.square().mean(1) for v in (e-est,e)],1))
                result=dict(physical=assess(m,bank),curve=torch.stack(all_error).mean(0).tolist())
                if repeat:
                    result['reversal']=evaluate_reversal(m,reverse_bank)
                runs.append(result)
        print(task,seed,flush=True)
    out=dict(train=ids[:64].tolist(),validation=ids[64:].tolist(),offsets=indices.tolist(),held=held,seeds=seeds,runs=rows)
    stem='stopped-action-repeat' if repeat else 'stopped-action'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--repeat' in sys.argv[2:])
