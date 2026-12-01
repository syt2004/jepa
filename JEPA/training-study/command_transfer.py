"""Choose off-trajectory predictions while fixing the readout on matched action/state pairs."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from episodic_displacement import hidden
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from protected_response import physical,predict
from witness_switch import pair_metrics


@torch.no_grad()
def quartet(m,h,u,s):
    # Choose a change to the preceding command whose effect overlaps its own prediction error.
    old=u[:,:-1]
    base=predict(m,h,old)
    e=base-s
    rows=[]
    for j in range(old.shape[-1]):
        v=torch.zeros_like(old)
        v[:,-1,j]=.125
        rows.append((predict(m,h,old+v)-predict(m,h,old-v))/.25)
    B=torch.stack(rows,1).double()
    U,sv,Vh=torch.linalg.svd(B,full_matrices=False)
    energy=sv.square()
    keep=energy.cumsum(1)-energy<.99*energy.sum(1,keepdim=True)
    delta=(U@(((Vh@e.double()[:,:,None]).squeeze(2)*keep/sv.clamp_min(1e-9))[:,:,None])).squeeze(2).float()
    delta*= (.5/delta.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-12)).clamp(max=1.)
    pm=[]
    for sign in (1,-1):
        a=u.clone()
        a[:,-2]+=sign*delta
        pm.append((s+predict(m,h,a[:,:-1])-base,m.action_encoder(a)))
    def feature(mid,ac):
        hist=torch.cat((h,mid[:,None]),1)
        return torch.cat([hidden(m,v,b)[:,-1].double() for v,b in zip(hist.split(64),ac.split(64))])
    return [feature(mid,ac) for mid,_ in pm for _,ac in pm],feature(s,m.action_encoder(u)),feature(base,m.action_encoder(u))


def learn(q,clean,imagined,idx,head):
    pp,pm,mp,mm=[v[idx] for v in q]
    # A change in readout in the right nullspace leaves each of these four predictions intact.
    A=torch.cat((pp,mm,clean[idx],imagined[idx]))
    _,s,Vh=torch.linalg.svd(A,full_matrices=False)
    Vh=Vh[s>1e-10*s[0]]
    X=torch.cat((pm,mp))
    null_X=X-(X@Vh.T)@Vh
    left,sv,right=torch.linalg.svd(null_X,full_matrices=False)
    keep=sv>1e-8*sv[0]
    left,sv,right=left[:,keep],sv[keep],right[keep]
    reg=.1*sv.square().mean()
    out={}
    for mode,targets in [('command',(mm,pp)),('state',(pp,mm))]:
        Y=(torch.cat(targets)-X)@head.T
        dw=right.T@((sv/(sv.square()+reg))[:,None]*(left.T@Y))
        # Remove finite-precision leakage after the projected solve.
        dw-=Vh.T@(Vh@dw)
        on=(A@dw).square().mean().sqrt()
        off=(X@dw).square().mean().sqrt()
        assert on<1e-6*(off+1e-12)
        out[mode]=(dw,{'matched_rms':float(on),'crossed_rms':float(off),
                       'fit_fraction':float(1-(X@dw-Y).square().sum()/Y.square().sum().clamp_min(1e-20))})
    return out


def run(task):
    logs=[panel(task,ROOT/k/task/'observations.npz') for k in ('prospective','timing','replication')]
    z,u=(torch.cat([p[i] for p in logs]) for i in (0,1))
    ids=np.concatenate([p[2] for p in logs])
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    cmds=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    layer=m.pred_proj.net[-1]
    initial={k:v.clone() for k,v in layer.state_dict().items()}
    phy=physical(task,set(ids))
    group,pre,previous,opt,true,next_a,y,dist=phy
    n,k,d=true.shape
    his=pre[:,None].expand(n,k,3,d).flatten(0,1)
    men=torch.cat((previous[:,None].expand(n,k,2,-1),opt[:,:,None]),2).flatten(0,1)
    fcmd=torch.cat((men[:,1:],next_a.repeat_interleave(k,0)),1)
    frozen_middle=predict(m,his,men)
    # Cross *real* states with real recorded commands from the other branches.
    def features(mid,actions):
        return torch.cat([hidden(m,v,w)[:,-1] for v,w in zip(
            torch.cat((his[:,1:],mid.reshape(n*k,1,d)),1).split(64),
            m.action_encoder(actions).split(64))]).reshape(n,k,-1)
    paired=features(true,fcmd)
    other_state=features(true.roll(1,1),fcmd)
    other_cmd=features(true,fcmd.reshape(n,k,3,-1).roll(1,1).flatten(0,1))
    @torch.no_grad()
    def evaluate():
        mid=predict(m,his,men)
        p=layer(features(mid,fcmd))
        ref=layer(paired)
        sc=pair_metrics((p.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy(),dist)
        sc.update(mse=(p-y).square().mean((1,2)).tolist(),
                  fixed_drift=(layer(features(frozen_middle,fcmd))-ref).square().mean((1,2)).tolist(),
                  state_read=(ref-layer(other_state)).square().mean((1,2)).tolist(),
                  command_read=(ref-layer(other_cmd)).square().mean((1,2)).tolist(),
                  paired_change=(ref-ref.roll(1,1)).square().mean((1,2)).tolist())
        return sc
    held,hu,held_ids=panel(task,HERE/f'fresh-{task}.npz')
    assert not set(held_ids)&set(ids)
    ac=m.action_encoder(cmds)
    native_feat=hidden(m,x[:,:3],ac).detach()
    def actual_mse(xs,acts):
        mid=predict(m,xs[:,:2],acts[:,:2])
        end=predict(m,torch.cat((xs[:,:2],mid[:,None]),1),acts)
        return ((mid-xs[:,2]).square().mean(-1)+(end-xs[:,3]).square().mean(-1))/2
    out={'test':group,'held':held_ids.tolist(),'seeds':{}}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(len(ids))
        fit,val=[(3*e[:,None]+np.arange(3)).flatten() for e in (order[:80],order[80:])]
        layer.load_state_dict(initial)
        layer.requires_grad_(True)
        optim=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
        rng=torch.Generator().manual_seed(seed)
        for _ in range(64):
            ix=fit[torch.randperm(len(fit),generator=rng)[:24].numpy()]
            one=layer(native_feat[ix])
            final=m.predict(torch.cat((x[ix,:2],one[:,1:2]),1),ac[ix])[:,-1]
            loss=(one-x[ix,1:]).square().mean()+(final-x[ix,3]).square().mean()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(),1.)
            optim.step()
        layer.requires_grad_(False)
        before=layer.weight.clone()
        q,clean,imagined=quartet(m,x[:,:2],cmds,x[:,2])
        row={'fit':ids[order[:80]].tolist(),'cal':ids[order[80:]].tolist(),'base':evaluate(),'arms':{}}
        row['base']['held_mse']=actual_mse(held[:,:4],hu[:,:3]).tolist()
        # Recompute all pairs using this seed's fitted writer before editing its shared readout.
        for name,(delta,stats) in learn(q,clean,imagined,fit,before.double()).items():
            # Fixed unit edit is the structural test. Also allow calibration on new factual clips.
            candidates=[]
            for alpha in (0.,.03125,.125,.5,1.):
                layer.weight.copy_(before+alpha*delta.T.float())
                candidates.append((float(actual_mse(x[val],cmds[val]).mean()),alpha))
            chosen=min(candidates)[1]
            entry={'cal_scale':chosen,'train_stats':stats}
            for scale_name,alpha in [('full',1.),('selected',chosen)]:
                layer.weight.copy_(before+alpha*delta.T.float())
                v=evaluate()
                v['held_mse']=actual_mse(held[:,:4],hu[:,:3]).tolist()
                entry[scale_name]=v
            row['arms'][name]=entry
        out['seeds'][str(seed)]=row
    (HERE/f'command-transfer-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'transfer',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
