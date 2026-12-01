"""A paired, short scratch test of a trainable versus stop-gradient empty-interval reference."""
import json
import sys
from time import perf_counter

import numpy as np
import torch

from action_landmarks import relation
from channel_reference import prepare
from elapsed_action import ElapsedJEPA
from method_pilot import HERE
from protected_pixels import images,make_model,resize,SIGReg
from spatial_current import scoring


def build(adim,mode,dropout=False):
    if dropout:
        from dropout_credit_pixels import setup
        m=setup(adim)
    else:
        m=make_model(adim)
    m.__class__=ElapsedJEPA
    m.configure(mode)
    return m


@torch.no_grad()
def assess(m,bank):
    h,pre,actions,y,dist=bank
    def encode(px):
        f=torch.cat([m.encode({"pixels":v[:,None]})["emb"][:,0]
                     for v in images(px).flatten(0,1).split(48)])
        return f.reshape(*px.shape[:2],-1)
    m.eval()
    h,y=encode(h),encode(y)
    n,k=y.shape[:2]
    mid=m.predict(h,m.action_encoder(pre))[:,-1:]
    history=torch.cat((h,mid),1).repeat_interleave(k,0)
    raw=torch.cat((pre.repeat_interleave(k,0),actions.repeat(n,1)[:,None]),1)
    q=m.predict(history,m.action_encoder(raw))[:,-1].reshape_as(y).double()
    y=y.double()
    cost=(q[:,:,None]-y[:,None]).square().mean(-1).numpy()
    r=scoring(cost,dist.numpy())
    g,f=relation(q),relation(y)
    agreement=(g*f).sum((1,2))
    wrong=((g.sum(0,keepdim=True)-g)*f).sum((1,2))/(n-1)
    r.update(shape=agreement.tolist(),context_advantage=(agreement-wrong).tolist())
    return r


def run(task,confirm=False):
    px,u,ids,held,bank=prepare(task)
    x=resize(px[:64])
    first_bank=bank
    first_ids=held.tolist()
    modes=("native","zero_head","live","clock","detached","clock_shuffle")
    seeds=(547,1783,3257,5641)
    if confirm:
        from action_frame_coordinates import run as render
        held,first,_,goals,cmd,dist=render(task,True,set(ids)|set(held),return_images=True)
        cmd=torch.from_numpy(cmd)
        torch.testing.assert_close(cmd[:,:,0],cmd[:,:1,0].expand_as(cmd[:,:,0]))
        torch.testing.assert_close(cmd[:,:,1],cmd[:1,:,1].expand_as(cmd[:,:,1]))
        bank=(resize(torch.from_numpy(first)[:,None]),cmd[:,0,:1],cmd[0,:,1],resize(torch.from_numpy(goals)),torch.from_numpy(dist))
        held=np.array(held)
        modes=("original",*modes)
        seeds=(2131,4451,6967)
    reg=SIGReg(num_proj=128)
    rows={mode:[] for mode in modes}
    for seed in seeds:
        for mode in modes:
            torch.manual_seed(seed)
            m=build(u.shape[-1],mode.removesuffix("_shuffle"),dropout=confirm).train()
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            rng=torch.Generator().manual_seed(seed+95)
            begin=perf_counter()
            for j in range(48):
                ix=torch.randperm(64,generator=rng)[:16]
                ti=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                raw=u[ix[:,None],ti[:,:3]]
                if mode.endswith("_shuffle"):
                    raw=raw.roll(1,0)
                z=m.encode({"pixels":images(x[ix[:,None],ti])})["emb"]
                if confirm:
                    torch.manual_seed(seed*379+j)
                pred=m.predict(z[:,:3],m.action_encoder(raw))
                torch.manual_seed(911*seed+j)
                loss=(pred-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            duration=perf_counter()-begin
            score=assess(m,bank)
            score["seconds"]=duration
            if confirm:
                score["first_bank"]=assess(m,first_bank)
            rows[mode].append(score)
        print(task,seed,flush=True)
    stem="elapsed-action-confirm" if confirm else "elapsed-action-pilot"
    out=dict(train=ids[:64].tolist(),held=held.tolist(),first_ids=first_ids,seeds=seeds,rows=rows)
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if not s.startswith("--")):
        run(task,"--confirm" in sys.argv)
