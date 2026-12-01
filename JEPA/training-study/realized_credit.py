"""Constrain the realized movement of a shared linear readout, after the Adam step."""
import torch
from torch.nn import functional as F


def witnesses(model,previous,act,p,truth,goal):
    """Return normals pointing away from the observed-middle reference cost gap."""
    b=len(p)
    controls=torch.cat([torch.cat((act[:,:-1],act[:,-1:].roll(k,0)),1)
                        for k in (0,2,4,6)]).detach()
    state=p.detach().repeat(4,1).requires_grad_()
    past=previous.detach().repeat(4,1,1)
    q=model.predict(torch.cat((past,state[:,None]),1),controls)[:,-1].reshape(4,b,-1)
    costs=(q-goal.detach()).square().mean(-1)
    g,=torch.autograd.grad(costs.sum(),state)
    g=g.reshape(4,b,-1)
    with torch.no_grad():
        observed=truth.repeat(4,1)
        ref=model.predict(torch.cat((past,observed[:,None]),1),controls)[:,-1].reshape(4,b,-1)
        ref=(ref-goal).square().mean(-1)
        signs=((costs[1:]-costs[:1])-(ref[1:]-ref[:1])).sign().T
        return (g[1:]-g[:1]).transpose(0,1).detach(),signs


def multipliers(gram,violation):
    # Dual active-set projection. Each added constraint is the largest
    # remaining violation. Inactive constraints have zero dual multiplier.
    n=len(violation)
    lam=torch.zeros_like(violation)
    active=torch.zeros(n,dtype=torch.bool,device=lam.device)
    tol=max(1e-13,float(violation.abs().max())*1e-7)
    for _ in range(4*n+1):
        v=(violation-gram@lam).masked_fill(active,-torch.inf)
        j=int(v.argmax())
        if v[j]<=tol:
            break
        active[j]=True
        for _ in range(n+1):
            ix=active.nonzero().flatten()
            if not len(ix):
                break
            K=gram[ix][:,ix]
            candidate=torch.linalg.lstsq(K,violation[ix,None],rcond=1e-12).solution[:,0]
            if (candidate>0).all():
                lam.zero_()
                lam[ix]=candidate
                break
            bad=candidate<=0
            ratio=lam[ix][bad]/(lam[ix][bad]-candidate[bad]).clamp_min(1e-25)
            keep=lam[ix]+ratio.min()*(candidate-lam[ix])
            lam[ix]=keep
            drop=ix[keep<=tol*1e-5]
            lam[drop]=0
            active[drop]=False
    return lam


@torch.no_grad()
def correct(layer,hidden,delta,normals,signs,mode):
    """hidden is the new readout input; delta is its complete realized state move."""
    h=F.pad(hidden.double(),(0,1),value=1.)
    norms=h.norm(dim=-1,keepdim=True)
    keys=h/norms
    n=F.normalize(normals.double(),dim=-1,eps=1e-25)
    signs=signs.double()
    if mode=='post_reverse':
        signs=-signs
    # A zero reference gap requires equality. Add both signs only for those rows.
    i,j=torch.meshgrid(torch.arange(len(h),device=h.device),torch.arange(n.shape[1],device=h.device),indexing='ij')
    zeros=(signs==0)
    idx=torch.cat((i.flatten(),i[zeros]))
    ns=torch.cat(((n*torch.where(zeros,1.,signs)[:,:,None]).flatten(0,1),-n[zeros]))
    hs=keys[idx]
    violation=(ns*delta.double()[idx]).sum(-1)/norms[idx,0]
    gram=(hs@hs.T)*(ns@ns.T)
    lam=multipliers(gram,violation)
    correction=-(ns*lam[:,None]).T@hs
    old_max=float(violation.clamp_min(0).max())
    new_max=float((violation-gram@lam).clamp_min(0).max())
    if mode!='audit':
        layer.weight.add_(correction[:,:-1].to(layer.weight))
        layer.bias.add_(correction[:,-1].to(layer.bias))
    return old_max,new_max,float(correction.norm())
