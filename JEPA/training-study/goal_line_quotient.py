"""Supervise logged plan prefixes modulo a common off-goal-line distance."""
import json
import sys
import torch
from torch.nn import functional as F
from method_pilot import HERE,SEEDS
from shared_goal_pixels import prepare,score
from spatial_reference import make_spatial
from protected_pixels import images,SIGReg


@torch.no_grad()
def nearest_equivalent(pred,true):
    p,y=pred.double(),true.double()
    origin=y.mean(1,keepdim=True)
    chord=y[:,1]-y[:,0]
    length=chord.norm(dim=-1)
    axis=chord/length.clamp_min(1e-12)[:,None]
    t=((p-origin)*axis[:,None]).sum(-1)
    normal=p-origin-t[...,None]*axis[:,None]
    radii=normal.norm(dim=-1)
    r1,r2=radii.unbind(1)
    middle=t.mean(1)
    lo=-torch.ones_like(length)
    hi=-lo
    for _ in range(40):
        lam=(lo+hi)/2
        f=2*length*middle-lam*length.square()+(r2/(1+lam)).square()-(r1/(1-lam)).square()
        lo,hi=torch.where(f>0,lam,lo),torch.where(f>0,hi,lam)
    lam=(lo+hi)/2
    s=middle-lam*length/2
    one=r1/(1-lam)
    two=r2/(1+lam)
    # At a singular endpoint one radius of the original forecast vanishes.
    # The boundary solution may have a positive radius in any normal direction.
    upper=(r1<1e-12)&(2*length*middle-length.square()+(r2/2).square()>0)
    lower=(r2<1e-12)&(2*length*middle+length.square()-(r1/2).square()<0)
    s=torch.where(upper,middle-length/2,torch.where(lower,middle+length/2,s))
    one=torch.where(lower,r1/2,one)
    two=torch.where(upper,r2/2,two)
    one=torch.where(upper,(two.square()+2*s*length).clamp_min(0).sqrt(),one)
    two=torch.where(lower,(one.square()-2*s*length).clamp_min(0).sqrt(),two)
    unit=normal/radii.clamp_min(1e-12)[...,None]
    fallback=F.one_hot(axis.abs().argmin(-1),axis.shape[1]).to(axis)
    fallback=F.normalize(fallback-(fallback*axis).sum(-1,keepdim=True)*axis,dim=-1)
    unit=torch.where((radii>1e-12)[...,None],unit,fallback[:,None])
    projected=y+s[:,None,None]*axis[:,None]+torch.stack((one,two),1)[...,None]*unit
    return torch.where((length>1e-8)[:,None,None],projected,y).to(pred)


def goal_loss(mid,end,true_mid,true_end,mode,stride=1):
    pred=torch.stack((mid,end),1)
    true=torch.stack((true_mid,true_end),1)
    e=pred-true
    point=e.square().mean()
    if mode=='point':
        return point
    if mode in ('exact','exact_scale','constraints'):
        if mode=='constraints':
            length=(true_end-true_mid).detach().norm(dim=-1)
            axis=F.normalize((true_end-true_mid).detach(),dim=-1,eps=1e-10)
            # Write the two residuals in terms of forecast errors, so that
            # target gradients use the same frozen geometry as the projection.
            separation=((e[:,1]-e[:,0])*axis).sum(-1)
            a=e[:,0]-length[:,None]*axis/2
            b=e[:,1]+length[:,None]*axis/2
            difference=b.norm(dim=-1)-a.norm(dim=-1)
            loss=(separation.square()+difference.square())/(4*mid.shape[-1])
            return torch.where(length>1e-8,loss,e.square().mean((1,2))).mean()
        nearest=nearest_equivalent(pred,true)
        delta=e-(nearest-true).detach()
        if mode=='exact_scale':
            scale=delta.detach().norm(dim=(1,2))/e.detach().norm(dim=(1,2)).clamp_min(1e-12)
            return (e.square().mean((1,2))*scale).mean()
        return delta.square().mean()
    chord=(true_end-true_mid).detach()
    if mode=='foreign':
        chord=chord.roll(stride,0)
    axis=F.normalize(chord,dim=-1,eps=1e-9)[:,None]
    along=(e*axis).sum(-1,keepdim=True)*axis
    normal=e-along
    size=normal.norm(dim=-1,keepdim=True)
    # Minimizing over a common nonnegative radius gives the arithmetic
    # mean of the two normal lengths. Envelope theorem: hold it fixed.
    # At a zero normal use the minimum-norm subgradient.
    r=size.detach().mean(1,keepdim=True)
    delta=normal.detach()/size.detach().clamp_min(1e-12)*r
    moved=e-delta
    valid=chord.norm(dim=1)>1e-8
    moved=torch.where(valid[:,None,None],moved,e)
    if mode=='scale':
        scale=(moved.detach().norm(dim=(1,2))/e.detach().norm(dim=(1,2)).clamp_min(1e-12))
        return (e.square().mean((1,2))*scale).mean()
    # The expression below has the exact scalar minimum also at a zero
    # normal, where the closest nonzero orientation is nonunique.
    risk=(along.square().sum(-1)+(size-r).square().squeeze(-1)).mean(1)/e.shape[-1]
    return torch.where(valid,risk,e.square().mean((1,2))).mean()


def logged_fork_loss(mid,end,true_mid,true_end,mode,matched_start):
    if not matched_start:
        return goal_loss(mid,end,true_mid,true_end,'point')
    total=0.
    for p,y in ((mid,true_mid),(end,true_end)):
        a,b=p.reshape(-1,2,p.shape[-1]).unbind(1)
        ya,yb=y.reshape(-1,2,y.shape[-1]).unbind(1)
        if mode=='foreign_pair':
            b,yb=b.roll(1,0),yb.roll(1,0)
        total=total+goal_loss(a,b,ya,yb,'exact' if mode=='foreign_pair' else mode)
    return total/2


@torch.no_grad()
def pair_starts(context,randomize):
    n=len(context)
    if randomize:
        # Minibatch order is already random.
        return torch.arange(0,n,2),torch.arange(1,n,2)
    distances=torch.cdist(context.flatten(1).detach(),context.flatten(1).detach()).square()
    i,j=torch.triu_indices(n,n,1)
    ranked=distances[i,j].argsort().tolist()
    used=set()
    left,right=[],[]
    for idx in ranked:
        a,b=int(i[idx]),int(j[idx])
        if a not in used and b not in used:
            used.update((a,b))
            left.append(a)
            right.append(b)
    assert len(used)==n
    return torch.tensor(left),torch.tensor(right)


def neighbor_loss(q,y,context,mode,identical=False):
    if identical and mode!='random':
        i,j=pair_starts(context,True)
    elif identical:
        # Pair candidates of distinct poses in this interleaved batch.
        i=torch.arange(0,len(q),2)
        j=(i+3)%len(q)
    else:
        i,j=pair_starts(context,mode=='random')
    anchor=context[:,-1].detach()
    p,t=q-anchor,y-anchor
    objective=mode if mode in ('constraints','exact_scale') else 'exact'
    return goal_loss(p[i],p[j],t[i],t[j],objective)


def run(task,modes):
    frames,actions,ids,test,bank=prepare(task)
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+1301)
        batches=[(torch.randperm(len(frames),generator=gen)[:16],
                  torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(256)]
        for mode in modes:
            torch.manual_seed(seed)
            m=make_spatial(actions.shape[-1])
            reg=SIGReg(num_proj=128)
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            for j,(ix,t) in enumerate(batches):
                m.train()
                z=m.encode({'pixels':images(frames[ix[:,None],t])})['emb']
                a=m.action_encoder(actions[ix[:,None],t[:,:3]])
                teacher=m.predict(z[:,:3],a)
                torch.manual_seed(seed*1103+j)
                base=(teacher-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                m.pred_proj.eval()
                mid=m.predict(z[:,:2],a[:,:2])[:,-1]
                q=m.predict(torch.cat((z[:,:2],mid[:,None]),1),a)[:,-1]
                term=(neighbor_loss(q,z[:,3],z[:,:2],mode[5:]) if mode.startswith('near_') else
                      goal_loss(mid,q,z[:,2],z[:,3],mode))
                loss=base+term
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            out=dict(seed=seed,test=test.tolist(),train=ids.tolist(),scores=score(m,bank),mode=mode)
            (HERE/f'goal-line-loss-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
            print(task,seed,mode,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],sys.argv[2:] or ('quotient','point','foreign','scale'))
