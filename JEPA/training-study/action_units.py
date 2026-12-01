"""Penalize the local displacement of the command that best explains a logged successor."""
import json
import sys

import numpy as np
import torch

from episodic_displacement import hidden
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from protected_response import physical, predict
from witness_switch import pair_metrics


@torch.no_grad()
def chart(model, h, u):
    cols=[]
    for j in range(u.shape[-1]):
        perturb=torch.zeros_like(u)
        perturb[:,-1,j]=.125
        cols.append((predict(model,h,u+perturb)-predict(model,h,u-perturb))/.25)
    left,sv,axis=torch.linalg.svd(torch.stack(cols,1).double(),full_matrices=False)
    return left.float(),sv.float(),axis.float()


def weights(sv):
    power=sv.square()
    mask=power.cumsum(1)-power<.99*power.sum(1,keepdim=True)
    inv=mask/sv.clamp_min(1e-7)
    w=inv.square()
    return inv,w/w.sum(1,keepdim=True).clamp_min(1e-16)


def auxiliary(err,axis,sv,mode):
    _,w=weights(sv)
    if mode=='foreign':
        axis=axis.roll(1,0)
        w=w.roll(1,0)
    if mode=='equal':
        w=(w>0)/(w>0).sum(1,keepdim=True).clamp_min(1)
    if mode=='flipped':
        # Reverse the weights only inside each retained span.
        index=((w>0).sum(1,keepdim=True)-1-torch.arange(w.shape[1],device=w.device)).clamp_min(0)
        w=torch.where(w>0,w.gather(1,index),0.)
    coeff=(axis@err.unsqueeze(-1)).squeeze(-1)
    if mode=='ordinary':
        return (coeff*w).sum()*0.
    return (coeff.square()*w).sum(1).mean()


def external(model,task,exclude):
    if task=='cube':
        with np.load(HERE/'segment-validation-branches-cube.npz') as first,np.load(HERE/'motion-follow-confirm-cube.npz') as nxt:
            np.testing.assert_array_equal(first['ids'],nxt['ids'])
            ids=first['ids']
            h=torch.from_numpy(first['pre'])
            actions=torch.cat((torch.from_numpy(first['prefix'])[:,None].expand(-1,6,-1,-1),
                               torch.from_numpy(first['branches'])[:,:,None],
                               torch.from_numpy(nxt['action'])[:,None].expand(-1,6,-1,-1)),2)
            target=torch.from_numpy(nxt['end'])
            dist=nxt['dist']
        h=h.repeat_interleave(6,0)
    else:
        with np.load(HERE/'logged-forks-pusht.npz') as f:
            ix=np.flatnonzero(~np.isin(f['groups'],list(exclude)))
            ids=f['groups'][ix]
            actions=torch.from_numpy(f['actions'][ix])
            target=torch.from_numpy(f['end'][ix])
            dist=f['dist'][ix]
            h=torch.from_numpy(f['start'][ix]).flatten(0,1)[:,None]
    assert len(ids)>0 and set(ids).isdisjoint(exclude)
    def score():
        path=h
        a=actions.flatten(0,1)
        for j in range(h.shape[1]-1,a.shape[1]):
            new=predict(model,path[:,-3:],a[:,max(0,j-2):j+1])
            path=torch.cat((path,new[:,None]),1)
        p=path[:,-1].reshape_as(target)
        cost=(p.double()[:,:,None]-target.double()[:,None]).square().mean(-1)
        sc=pair_metrics(cost.numpy(),dist)
        sc['endpoint']=(p-target).square().mean((1,2)).tolist()
        return sc
    return ids.tolist(),score


def run(task,confirm=False):
    chunks=[panel(task,ROOT/name/task/'observations.npz') for name in ('prospective','timing','replication')]
    z,u=(torch.cat([part[j] for part in chunks]) for j in (0,1))
    groups=np.concatenate([part[2] for part in chunks])
    assert len(set(groups))==len(groups)
    x=z.unfold(1,5,1).transpose(2,3).flatten(0,1)
    cmds=u.unfold(1,4,1).transpose(2,3).flatten(0,1)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    layer=m.pred_proj.net[-1]
    original={k:v.clone() for k,v in layer.state_dict().items()}
    ac=m.action_encoder(cmds)
    clean=hidden(m,x[:,:3],ac[:,:3]).detach()
    _,train_s,train_ax=chart(m,x[:,:3],cmds[:,:3])
    ids,h,prefix,branch,real,next_a,end,dist=physical(task,set(groups))
    n,k,d=real.shape
    history=h.repeat_interleave(k,0)
    offered=torch.cat((prefix.repeat_interleave(k,0),branch.reshape(n*k,1,-1)),1)
    nxt=torch.cat((offered[:,1:],next_a.repeat_interleave(k,0)),1)
    left,sv,axis=chart(m,history,offered)
    inv,w=weights(sv)
    raw_mid=predict(m,history,offered)
    def action_error(p):
        err=real.reshape(n*k,d)-p
        return (left@(((axis@err.unsqueeze(-1)).squeeze(-1)*inv).unsqueeze(-1))).squeeze(-1)
    @torch.no_grad()
    def evaluate():
        mid=predict(m,history,offered)
        y=predict(m,torch.cat((history[:,1:],mid[:,None]),1),nxt).reshape(n,k,d)
        costs=(y.double()[:,:,None]-end.double()[:,None]).square().mean(-1)
        scores=pair_metrics(costs.numpy(),dist)
        err=mid-real.reshape(n*k,d)
        coord=(axis@err.unsqueeze(-1)).squeeze(-1)
        scores.update(inverse=action_error(mid).square().reshape(n,k,-1).mean((1,2)).tolist(),
                      normalized=(coord.square()*w).sum(-1).reshape(n,k).mean(1).tolist(),
                      tangent=(coord.square()*(inv>0)).sum(-1).reshape(n,k).mean(1).tolist(),
                      middle=err.square().reshape(n,k,d).mean((1,2)).tolist(),
                      endpoint=(y-end).square().mean((1,2)).tolist())
        return scores
    delta=action_error(raw_mid)
    delta*= (.5/delta.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-10)).clamp(max=1.)
    result=dict(train=groups.tolist(),test=ids,original=evaluate(),oracle={},seeds={})
    if confirm:
        group_extra,measure=external(m,task,set(groups)|set(ids))
        result.update(external=group_extra,external_native=measure())
    for mode,shift in [('toward',delta),('away',-delta),('foreign',delta.reshape(n,k,-1).roll(1,0).flatten(0,1))]:
        menu=offered.clone()
        menu[:,-1]+=shift
        repaired=predict(m,history,menu)
        y=predict(m,torch.cat((history[:,1:],repaired[:,None]),1),nxt).reshape(n,k,d)
        costs=(y.double()[:,:,None]-end.double()[:,None]).square().mean(-1)
        row=pair_metrics(costs.numpy(),dist)
        row['middle']=(repaired-real.flatten(0,1)).square().reshape(n,k,d).mean((1,2)).tolist()
        result['oracle'][mode]=row
    for seed in SEEDS:
        row={}
        gen=torch.Generator().manual_seed(seed)
        batches=[2*torch.randperm(len(groups),generator=gen)[:24]+torch.randint(2,(24,),generator=gen) for _ in range(96)]
        for mode in ('ordinary','inverse','equal','flipped','foreign'):
            layer.load_state_dict(original)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                one=layer(clean[ix])
                mid=one[:,-1]
                continued=m.predict(torch.cat((x[ix,1:3],mid[:,None]),1),ac[ix,1:])[:,-1]
                loss=(one-x[ix,1:4]).square().mean()+(continued-x[ix,4]).square().mean()
                loss=loss+auxiliary(mid-x[ix,3],train_ax[ix],train_s[ix],mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            row[mode]=measure() if confirm else evaluate()
        result['seeds'][str(seed)]=row
    prefix='action-units-confirm' if confirm else 'action-units'
    (HERE/f'{prefix}-{task}.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    print(task,'finished',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--confirm' in sys.argv[2:])
