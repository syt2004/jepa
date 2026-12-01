"""Paired short from-scratch LeWM trial, including physical controls for action blindness."""
import copy
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig,ViTModel

from choice_pixels import images,JEPA,ARPredictor,Embedder,MLP,SIGReg
from method_pilot import HERE
from protected_response import project
from witness_switch import pair_metrics


def resize(raw):
    shape=raw.shape[:-3]
    flat=raw.reshape(-1,*raw.shape[-3:])
    return torch.cat([F.interpolate(v.permute(0,3,1,2).float(),(64,64),mode='bilinear',
                                    align_corners=False,antialias=True).round().byte().permute(0,2,3,1)
                      for v in flat.split(48)]).reshape(*shape,64,64,3)


def make_model(adim):
    v=ViTModel(ViTConfig(hidden_size=48,intermediate_size=192,num_attention_heads=3,num_hidden_layers=2,
                          image_size=64,patch_size=8),add_pooling_layer=False)
    return JEPA(v,ARPredictor(num_frames=3,depth=2,heads=3,dim_head=16,mlp_dim=192,
                              input_dim=48,hidden_dim=48,output_dim=48),
                Embedder(input_dim=adim,emb_dim=48),
                MLP(48,192,48,norm_fn=nn.BatchNorm1d),MLP(48,192,48,norm_fn=nn.BatchNorm1d))


@torch.no_grad()
def batch_axes(model,h,u,full=False):
    n,t,d=u.shape
    v=torch.eye(d)*.125
    delta=torch.cat((v,-v))
    seq=u[:,None].expand(n,2*d,t,d).clone()
    seq[:,:,-1]+=delta
    history=h[:,None].expand(n,2*d,t,h.shape[-1]).flatten(0,1)
    out=model.predict(history,model.action_encoder(seq.flatten(0,1)))[:,-1].reshape(n,2*d,-1)
    plus,minus=out.chunk(2,1)
    left,s,ax=torch.linalg.svd(((plus-minus)/.25).double(),full_matrices=False)
    sq=s.square()
    mask=sq.cumsum(1)-sq<.99*sq.sum(1,keepdim=True)
    return (left,s,ax,mask) if full else (ax.float(),mask)


def crossed_loss(model,z,act,mid,mode):
    with torch.no_grad():
        h=z[:,:2]
        left,sv,ax,mask=batch_axes(model,h,act[:,:2],full=True)
        coefficients=(ax@(mid-z[:,2]).double().unsqueeze(-1)).squeeze(-1)
        delta=(left@((coefficients*mask/sv.clamp_min(1e-9)).unsqueeze(-1))).squeeze(-1).float()
        delta*= (.5/delta.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-12)).clamp(max=1.)
        hi,lo=act.clone(),act.clone()
        hi[:,1]+=delta
        lo[:,1]-=delta
        commands=torch.cat((hi,lo))
        mapped=model.predict(h.repeat(2,1,1),model.action_encoder(commands[:,:2]))[:,-1]
        states=(z[:,2]-mid).repeat(2,1)+mapped
        history=torch.cat((h.repeat(2,1,1),states[:,None]),1)
        targets=model.predict(history,model.action_encoder(commands))[:,-1]
    mismatch=model.predict(history,model.action_encoder(torch.cat((lo,hi))))[:,-1]
    target=targets.roll(len(z),0) if mode=='command' else targets
    return float(mode!='matched_two')*(mismatch-target).square().mean()


def run(seed,transfer=False,units=False,backcast=False,action_witness=False,strips=False):
    with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
        ids=f['groups']
        raw=resize(torch.from_numpy(f['frames']))
        u=torch.from_numpy(f['actions'])
        all_dist=f['dist']
    assert len(set(ids))==len(ids)==112
    torch.manual_seed(seed)
    m=make_model(u.shape[-1])
    reg=SIGReg(num_proj=128)
    opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+213)
    switch,total=(768,1024) if units or backcast else (192,384)
    if backcast:
        from backcast_radius import StreamingBackcast
        bank=StreamingBackcast(action=action_witness)
    if units:
        from action_units import auxiliary
    batches=[(torch.randperm(64,generator=gen)[:16],torch.randint(6,(16,),generator=gen),
              torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(total)]
    def step(j,mode):
        m.train()
        ii,arm,t=batches[j]
        act=u[ii[:,None],arm[:,None],t[:,:3]]
        frames=images(raw[ii[:,None],arm[:,None],t])
        z=m.encode({'pixels':frames})['emb']
        a=m.action_encoder(act)
        one=m.predict(z[:,:3],a)
        torch.manual_seed(seed*1009+j)
        loss=(one-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
        m.pred_proj.eval()
        mid=m.predict(z[:,:2],a[:,:2])[:,-1]
        hist=torch.cat((z[:,:2],mid[:,None]),1)
        end=m.predict(hist,a)[:,-1]
        loss=loss+(end-z[:,3]).square().mean()
        if backcast:
            loss=loss+bank.loss(j,ii,z,act,mid,mode)
        elif units and mode!='warm':
            _,sv,ax,_=batch_axes(m,z[:,:2].detach(),act[:,:2],full=True)
            loss=loss+auxiliary(mid-z[:,2].detach(),ax.float(),sv.float(),mode)
        elif mode in ('command','state','matched_two'):
            loss=loss+crossed_loss(m,z,act,mid,mode)
        elif mode!='warm':
            with torch.no_grad():
                ax,mask=batch_axes(m,z[:,:2],act[:,:2])
                err=mid-z[:,2]
                if mode=='foreign':
                    ax=ax.roll(1,0)
                d=err-project(err,ax,mask) if mode in ('protected','foreign') else err
                d=F.normalize(d,dim=-1,eps=1e-10)*err.norm(dim=1,keepdim=True)
            # Auxiliary gradients update the reader and action encoder, using a detached
            # observed context in every arm. Ordinary two-step supervision updates all modules.
            plus=torch.cat((z[:,:2],(z[:,2]+d)[:,None]),1).detach()
            minus=torch.cat((z[:,:2],(z[:,2]-d)[:,None]),1).detach()
            both=m.predict(torch.cat((plus,minus)),a.repeat(2,1,1))[:,-1]
            hi,lo=both.chunk(2,0)
            loss=loss+float(mode!='two')*((hi-lo)/2).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()

    saved_costs={}

    @torch.no_grad()
    def evaluate(subset=slice(80,None)):
        m.eval()
        def encode(frames):
            return torch.cat([m.encode({'pixels':images(v[:,None])})['emb'][:,0] for v in frames.split(64)])
        # Every candidate at a given pose sees the identical initial image.
        init=encode(raw[subset,0,0]).repeat_interleave(6,0)[:,None]
        goals=encode(raw[subset,:,-1].flatten(0,1)).reshape(-1,6,48)
        path=init
        a=m.action_encoder(u[subset].flatten(0,1))
        for j in range(5):
            path=torch.cat((path,m.predict(path[:,-3:],a[:,max(0,j-2):j+1])[:,-1:]),1)
        pred=path[:,-1].reshape_as(goals)
        scores={}
        for key,q in [('rollout',pred),('shuffle',pred.roll(1,1)),('images',goals)]:
            cost=(q.double()[:,:,None]-goals.double()[:,None]).square().mean(-1)
            scores[key]=pair_metrics(cost.numpy(),all_dist[subset])
        # Rank and absolute scale make collapsed/low-action regimes visible.
        flat=goals.flatten(0,1).double()
        sv=torch.linalg.svdvals(flat-flat.mean(0))
        prob=sv/sv.sum().clamp_min(1e-12)
        scores['rank']=float(torch.exp(-(prob*prob.clamp_min(1e-14).log()).sum()))
        scores['action_spread']=float((pred-pred.mean(1,keepdim=True)).square().mean())
        scores['goal_spread']=float((goals-goals.mean(1,keepdim=True)).square().mean())
        if backcast:
            # Save costs independent of the state-archive extraction. They are
            # sufficient for physical scoring at every horizon without retraining.
            key_prefix=str(len(saved_costs))
            scores['cost_key']=key_prefix
            for t in (1,2,3,4,5):
                goal=goals if t==5 else encode(raw[subset,:,t].flatten(0,1)).reshape_as(goals)
                q=path[:,t].reshape_as(goals)
                for key,v in [('rollout',q),('images',goal)]:
                    c=(v.double()[:,:,None]-goal.double()[:,None]).square().mean(-1)
                    saved_costs[f'{key_prefix}-{t}-{key}']=c.numpy()
        return scores
    for j in range(switch):
        step(j,'warm')
    saved=copy.deepcopy(m.state_dict())
    optimizer=copy.deepcopy(opt.state_dict())
    if backcast:
        bank_state=copy.deepcopy(bank)
    out=dict(seed=seed,train=ids[:64].tolist(),test=ids[80:].tolist(),warm=evaluate(),
             params=sum(q.numel() for q in m.parameters()),arms={})
    modes=('matched_two','command','state') if transfer else ('two','protected','whole','foreign')
    if units:
        modes=('ordinary','inverse','equal','flipped','foreign')
        out.update(extra_test=ids[64:80].tolist(),switch=switch,total=total)
    if backcast:
        modes=(('ordinary','radius','zero','foreign','symmetric') if action_witness
               else ('ordinary','radius','cycle','center','foreign','persistence'))
        if strips:
            modes=('ordinary','entries','permuted_entries','identity_entries','undershoot')
        out.update(extra_test=ids[64:80].tolist(),switch=switch,total=total)
    for mode in modes:
        m.load_state_dict(saved)
        opt.load_state_dict(copy.deepcopy(optimizer))
        if backcast:
            bank=copy.deepcopy(bank_state)
        for j in range(switch,total):
            step(j,mode)
        out['arms'][mode]=evaluate()
        if units or backcast:
            out['arms'][mode]['extra']=evaluate(slice(64,80))
        print('pixels',seed,mode,flush=True)
    stem='command-pixels' if transfer else 'protected-pixels'
    if units:
        stem='unit-pixels'
    if backcast:
        stem='action-witness-pixels' if action_witness else 'backcast-pixels'
        if strips:
            stem='backcast-entries-pixels'
        np.savez_compressed(HERE/f'{stem}-costs-{seed}.npz',**saved_costs)
    (HERE/f'{stem}-pusht-{seed}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    torch.set_num_threads(2)
    witness='--action-witness' in sys.argv[2:]
    strips='--strips' in sys.argv[2:]
    run(int(sys.argv[1]),'--transfer' in sys.argv[2:],'--units' in sys.argv[2:],
        witness or strips or '--backcast' in sys.argv[2:],witness,strips)
