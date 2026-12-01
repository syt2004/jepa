"""Charge a forecast only for backward inconsistency exceeding that of its real successor."""
import json
import sys
from collections import deque

import numpy as np
import torch
from torch.nn import functional as F

from action_units import external
from episodic_displacement import hidden
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from protected_response import physical, predict
from witness_switch import pair_metrics


def backward_fit(z,u):
    after=z[:,1:].flatten(0,1).double()
    before=z[:,:-1].flatten(0,1).double()
    features=torch.cat((after,u.flatten(0,1).double()),1)
    mu=features.mean(0)
    sd=features.std(0).clamp_min(.05)
    design=(features-mu)/sd
    y=before-after
    gram=design.T@design
    reg=.1*gram.diag().mean()
    coef=torch.linalg.solve(gram+reg*torch.eye(len(gram)),design.T@(y-y.mean(0)))/sd[:,None]
    bias=y.mean(0)-mu@coef
    D=after.shape[-1]
    return (torch.eye(D)+coef[:D]).float(),coef[D:].float(),bias.float()


def rms(vector):
    return torch.linalg.vector_norm(vector,dim=-1)/vector.shape[-1]**.5


def penalty(rp,rz,mode):
    ext=rms(rp)
    if mode=='ordinary':
        return 0.*ext.mean()
    if mode=='cycle':
        return ext.square().mean()
    if mode=='center':
        return (rp-rz).square().mean()
    if mode in ('entries','permuted_entries','identity_entries','undershoot','scaled_entries'):
        bound=rz.abs()
        if mode=='permuted_entries':
            bound=bound.roll(1,0)
        gap=rp.abs()-bound
        if mode=='undershoot':
            gap=-gap
        return gap.clamp_min(0.).square().mean()
    radius=rms(rz)
    if mode=='foreign':
        radius=radius.roll(1,0)
    return (ext-radius).clamp_min(0.).square().mean()


class StreamingBackcast:
    """Use a recent buffer from the other half of the training poses."""
    def __init__(self,action=False):
        self.buffers=[deque(maxlen=24),deque(maxlen=24)]
        self.readers=[None,None]
        self.action=action

    def loss(self,j,pose,z,act,p,mode):
        fold=(pose>=32).long()
        if j%16==0 and all(len(b)>=8 for b in self.buffers):
            fit=backward_fit
            if self.action:
                from action_witness_radius import fit
            for i in (0,1):
                zs,us=zip(*self.buffers[1-i])
                self.readers[i]=fit(torch.cat(zs),torch.cat(us))
        value=p.sum()*0.
        if mode!='warm':
            assert all(r is not None for r in self.readers)
            pred=p.new_zeros(len(p),self.readers[0][0].shape[-1])
            truth=torch.zeros_like(pred)
            if self.action:
                proposal=torch.zeros_like(p)
                from action_witness_radius import target
            for i in (0,1):
                mask=fold==i
                R,T,b=self.readers[i]
                off=(z[mask,1].detach()@T+b-act[mask,1] if self.action
                     else act[mask,1]@T+b-z[mask,1].detach())
                pred[mask]=p[mask]@R+off
                truth[mask]=z[mask,2].detach()@R+off
            if self.action:
                for i in (0,1):
                    mask=fold==i
                    if not mask.any():
                        continue
                    R=self.readers[i][0]
                    # Swap radii over the entire batch, with the same donors as other arms.
                    ref=truth.roll(1,0)[mask] if mode=='foreign' else truth[mask]
                    with torch.no_grad():
                        proposal[mask]=target(p[mask],pred[mask],ref,R,'radius' if mode=='foreign' else mode)
                        if mode=='symmetric':
                            direction=F.normalize(pred[mask]@R.T,dim=1)
                            proposal[mask]=p[mask]-((p[mask]-z[mask,2])*direction).sum(1,keepdim=True)*direction
                value=float(mode!='ordinary')*(p-proposal.detach()).square().mean()
            if mode in ('persistence','identity_entries'):
                pred,truth=p-z[:,1].detach(),z[:,2].detach()-z[:,1].detach()
            if not self.action:
                value=penalty(pred,truth,mode)
        for i in (0,1):
            mask=fold==i
            if mask.any():
                self.buffers[i].append((z[mask].detach(),act[mask].detach()))
        return value


def run(task,strips=False):
    parts=[panel(task,ROOT/folder/task/'observations.npz') for folder in ('prospective','timing','replication')]
    z,u=(torch.cat([p[j] for p in parts]) for j in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    assert len(set(ids))==112
    x=z.unfold(1,5,1).transpose(2,3).flatten(0,1)
    a=u.unfold(1,4,1).transpose(2,3).flatten(0,1)
    model=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer=model.pred_proj.net[-1]
    init={k:v.clone() for k,v in layer.state_dict().items()}
    ac=model.action_encoder(a)
    feat=hidden(model,x[:,:3],ac[:,:3]).detach()
    groups,h,prefix,options,real,nxt,end,dist=physical(task,set(ids))
    n,k,d=real.shape
    past=h.repeat_interleave(k,0)
    menu=torch.cat((prefix.repeat_interleave(k,0),options.reshape(n*k,1,-1)),1)
    following=torch.cat((menu[:,1:],nxt.repeat_interleave(k,0)),1)
    extra_ids,more=(external(model,task,set(ids)|set(groups)) if task in ('pusht','cube') else ([],None))
    def assess(p):
        q=predict(model,torch.cat((past[:,1:],p[:,None]),1),following).reshape(n,k,d)
        row=pair_metrics((q.double()[:,:,None]-end.double()[:,None]).square().mean(-1).numpy(),dist)
        row.update(middle=(p.reshape_as(real)-real).square().mean((1,2)).tolist(),
                   end=(q-end).square().mean((1,2)).tolist())
        return row
    p0=predict(model,past,menu)
    pack=dict(train=ids.tolist(),test=groups,external=extra_ids,base=assess(p0),seeds={})
    # Cross-fit the reverse map: each forward-training window uses a reverse
    # reader fitted on different trajectories, including all its adjacent frames.
    for seed in SEEDS:
        folds=np.array_split(np.random.default_rng(seed).permutation(len(ids)),2)
        R,T,b=backward_fit(z,u)
        rt=real.flatten(0,1)@R+menu[:,-1]@T+b-past[:,-1]
        rp=p0@R+menu[:,-1]@T+b-past[:,-1]
        direction=F.normalize(rp@R.T,dim=-1)
        err=p0-real.flatten(0,1)
        correct=(direction*err).sum(1)
        if 'geometry' not in pack:
            radii=(rms(rp)-rms(rt)).clamp_min(0.)
            L=torch.linalg.matrix_norm(R,ord=2)
            assert (radii<=L*rms(err)+1e-5).all()
            rv=rms(rp)
            # Project onto the local tangent halfspace of the true admissible
            # radius. This is a diagnostic that reveals one scalar from the future.
            lengths=(radii*d**.5*rp.norm(dim=1)/(rp@R.T).norm(dim=1).clamp_min(1e-8))
            def group(v):
                return v.reshape(n,k,-1).mean((1,2)).tolist()
            geom=dict(reverse_true=group(rt.square()),reverse_pred=group(rp.square()),
                      persistence=group((real.flatten(0,1)-past[:,-1]).square()),
                      energy=group(err.square()),cert_energy=group((radii/L).square()),
                      active=group((rv>rms(rt)).float()),sign=group((correct>0).float()),
                      truth=assess(p0-direction*correct.clamp_min(0.)[:,None]),
                      radius=assess(p0-direction*lengths[:,None]),
                      wrong=assess(p0-direction*lengths.reshape(n,k).roll(1,0).reshape(-1,1)),
                      L=float(L))
            pack['geometry']=geom
        matrices=torch.zeros(2,d,d)
        constants=torch.zeros(len(x),d)
        index=torch.empty(len(x),dtype=torch.long)
        for f in range(2):
            other=folds[1-f]
            idx=(2*folds[f][:,None]+np.arange(2)).flatten()
            Q,U,c=backward_fit(z[other],u[other])
            matrices[f]=Q
            constants[idx]=a[idx,2]@U+c-x[idx,2]
            index[idx]=f
        truth=(x[:,3:4]@matrices[index]).squeeze(1)+constants
        rng=torch.Generator().manual_seed(seed)
        batches=[2*torch.randperm(len(ids),generator=rng)[:24]+torch.randint(2,(24,),generator=rng) for _ in range(96)]
        row={}
        modes=(('ordinary','entries','scaled_entries','permuted_entries','identity_entries','undershoot')
               if strips else ('ordinary','radius','cycle','center','foreign','persistence'))
        for mode in modes:
            layer.load_state_dict(init)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                one=layer(feat[ix])
                p=one[:,-1]
                y=model.predict(torch.cat((x[ix,1:3],p[:,None]),1),ac[ix,1:])[:,-1]
                risk=(one-x[ix,1:4]).square().mean()+(y-x[ix,4]).square().mean()
                rp=(p[:,None]@matrices[index[ix]]).squeeze(1)+constants[ix]
                rz=truth[ix]
                if mode in ('persistence','identity_entries'):
                    rp,rz=p-x[ix,2],x[ix,3]-x[ix,2]
                term=penalty(rp,rz,mode)
                if mode=='scaled_entries':
                    with torch.no_grad():
                        gap=(rp.abs()-rz.abs()).clamp_min(0.)*rp.sign()
                        gradient=(gap[:,None]@matrices[index[ix]].mT).squeeze(1)
                        phi=feat[ix,-1]
                        scale=(.25*((p-x[ix,3]).T@phi).norm()/(gradient.T@phi).norm().clamp_min(1e-12)).clamp(max=100.)
                    term=scale*term
                loss=risk+term
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            pred=predict(model,past,menu)
            scores=assess(pred)
            scores['excess']=(rms(pred@R+menu[:,-1]@T+b-past[:,-1])-rms(rt)).clamp_min(0.).square().reshape(n,k).mean(1).tolist()
            if more is not None:
                scores['extra']=more()
            row[mode]=scores
        pack['seeds'][str(seed)]=row
    name='backcast-entries' if strips else 'backcast-radius'
    (HERE/f'{name}-{task}.json').write_text(json.dumps(pack,allow_nan=False),encoding='utf8')
    print(task,'backcast',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--strips' in sys.argv[2:])
