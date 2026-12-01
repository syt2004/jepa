"""A recorded action is a witness with transition-specific ambiguity; fit its feasible set."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_units import external
from backcast_radius import rms
from episodic_displacement import hidden
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from protected_response import physical,predict
from witness_switch import pair_metrics


def fit(z,u):
    x=z[:,:-1].flatten(0,1).double()
    y=z[:,1:].flatten(0,1).double()
    a=u.flatten(0,1).double()
    D=x.shape[-1]
    X=torch.cat((y-x,x),1)
    mu=X.mean(0)
    scale=X.std(0).clamp_min(.02)
    design=(X-mu)/scale
    gram=design.T@design
    w=torch.linalg.solve(gram+.1*gram.diag().mean()*torch.eye(len(gram)),design.T@(a-a.mean(0)))/scale[:,None]
    return w[:D].float(),(w[D:]-w[:D]).float(),(a.mean(0)-mu@w).float()


def target(p,pred,true,R,mode):
    # All three inputs defining the pseudo-target are detached from gradient updates.
    v=pred if R.ndim==2 else pred[:,None]
    grad=v@R.mT
    grad=grad.reshape(len(p),-1)
    rad=rms(true)
    if mode=='zero':
        rad=rad*0.
    if mode=='foreign':
        rad=rad.roll(1,0)
    slope=grad.norm(dim=1)/pred.norm(dim=1).clamp_min(1e-12)/pred.shape[-1]**.5
    length=(rms(pred)-rad).clamp_min(0.)/slope.clamp_min(1e-9)
    return p-length[:,None]*F.normalize(grad,dim=1)


def run(task,budget=False):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([v[j] for v in parts]) for j in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    x=z.unfold(1,5,1).transpose(2,3).flatten(0,1)
    a=u.unfold(1,4,1).transpose(2,3).flatten(0,1)
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer=m.pred_proj.net[-1]
    raw={k:v.clone() for k,v in layer.state_dict().items()}
    ac=m.action_encoder(a)
    ff=hidden(m,x[:,:3],ac[:,:3]).detach()
    groups,h,prefix,opts,s,nxt,end,dist=physical(task,set(ids))
    n,k,d=s.shape
    h=h.repeat_interleave(k,0)
    menu=torch.cat((prefix.repeat_interleave(k,0),opts.reshape(n*k,1,-1)),1)
    fol=torch.cat((menu[:,1:],nxt.repeat_interleave(k,0)),1)
    extra,more=external(m,task,set(ids)|set(groups)) if task in ('cube','pusht') else ([],None)
    def score(p):
        y=predict(m,torch.cat((h[:,1:],p[:,None]),1),fol).reshape(n,k,d)
        row=pair_metrics((y.double()[:,:,None]-end.double()[:,None]).square().mean(-1).numpy(),dist)
        row['middle']=(p-s.flatten(0,1)).square().reshape(n,k,d).mean((1,2)).tolist()
        return row
    old=predict(m,h,menu)
    R,T,b=fit(z,u)
    offset=h[:,-1]@T+b-menu[:,-1]
    rp,rz=old@R+offset,s.flatten(0,1)@R+offset
    p=target(old,rp,rz,R,'radius')
    gain=(old-s.flatten(0,1)).square().sum(1)-(p-s.flatten(0,1)).square().sum(1)
    assert (gain+1e-4>=(p-old).square().sum(1)).all()
    pack=dict(train=ids.tolist(),test=groups,external=extra,base=score(old),oracle=score(p),
              zero=score(target(old,rp,rz,R,'zero')),seeds={})
    # On held-out physical forks, locate how well the backward readout
    # discriminates among the six input commands before using it for training.
    acts=menu[:,-1].reshape(n,k,-1)
    def closed_set(estimate):
        distances=(estimate.reshape(n,k,1,-1)-acts[:,None]).square().mean(-1)
        actual=distances.diagonal(dim1=1,dim2=2).unsqueeze(-1)
        comparisons=distances-actual
        return (((comparisons>0).float()+.5*(comparisons==0)).sum((1,2))-.5*k).div(k*(k-1)).tolist()
    pack['action_rank']={name:closed_set(err+menu[:,-1]) for name,err in [('real',rz),('predicted',rp)]}
    for seed in SEEDS:
        halves=np.array_split(np.random.default_rng(seed).permutation(len(ids)),2)
        M=torch.empty(2,d,u.shape[-1])
        C=torch.empty(len(x),u.shape[-1])
        I=torch.empty(len(x),dtype=torch.long)
        for j in (0,1):
            ix=(2*halves[j][:,None]+np.arange(2)).flatten()
            M[j],N,c=fit(z[halves[1-j]],u[halves[1-j]])
            C[ix]=x[ix,2]@N+c-a[ix,2]
            I[ix]=j
        teacher=(x[:,3:4]@M[I]).squeeze(1)+C
        gen=torch.Generator().manual_seed(seed)
        batches=[2*torch.randperm(len(ids),generator=gen)[:24]+torch.randint(2,(24,),generator=gen) for _ in range(96)]
        row={}
        modes=('ordinary','radius','zero','foreign','symmetric')+ (('gated',) if budget else ())
        for mode in modes:
            layer.load_state_dict(raw)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            achieved=[]
            for ix in batches:
                one=layer(ff[ix])
                mid=one[:,-1]
                next_pred=m.predict(torch.cat((x[ix,1:3],mid[:,None]),1),ac[ix,1:])[:,-1]
                loss=(one-x[ix,1:4]).square().mean()+(next_pred-x[ix,4]).square().mean()
                with torch.no_grad():
                    err=(mid[:,None]@M[I[ix]]).squeeze(1)+C[ix]
                    shifted=target(mid.detach(),err,teacher[ix],M[I[ix]],mode)
                    if mode=='gated':
                        good=(rms(err)>rms(teacher[ix]))[:,None]
                        shifted=torch.where(good,x[ix,3],mid)
                    if mode=='symmetric':
                        norm=F.normalize((err[:,None]@M[I[ix]].mT).squeeze(1),dim=1)
                        shifted=mid-((mid-x[ix,3])*norm).sum(1,keepdim=True)*norm
                    scale=1.
                    if budget:
                        phi=ff[ix,-1]
                        primary=((mid-x[ix,3]).T@phi).norm()
                        aux=((mid-shifted).T@phi).norm()
                        scale=(.25*primary/aux.clamp_min(1e-12)).clamp(max=100.)
                        achieved.append(float(scale*aux/primary.clamp_min(1e-12)))
                loss=loss+float(mode!='ordinary')*scale*(mid-shifted).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            row[mode]=score(predict(m,h,menu))
            if budget:
                row[mode]['gradient_ratio']=np.mean(achieved) if mode!='ordinary' else 0.
            if more:
                row[mode]['extra']=more()
        pack['seeds'][str(seed)]=row
    name='action-witness-budget' if budget else 'action-witness-radius'
    (HERE/f'{name}-{task}.json').write_text(json.dumps(pack,allow_nan=False),encoding='utf8')
    print(task,'action witness',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--budget' in sys.argv[2:])
