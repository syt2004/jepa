"""Nearest shared set of forecasts with correct cost differences on the goal span."""
import torch


@torch.no_grad()
def shared_projection(pred, truth):
    # Intended for a small logged action menu in a higher-dimensional latent space.
    p, y = pred.double(), truth.double()
    b, k, d = p.shape
    if not 2 <= k < d:
        raise ValueError("Expected at least two actions and more latent dimensions than actions")
    origin = y.mean(1, keepdim=True)
    scale = ((p-origin).square().sum(-1).mean(1) + (y-origin).square().sum(-1).mean(1)).sqrt()
    scale = scale.clamp_min(1e-14)[:, None, None]
    p, y = (p-origin)/scale, (y-origin)/scale
    _, singular, basis = torch.linalg.svd(y, full_matrices=False)
    basis = basis * (singular > singular[:, :1]*1e-10 + 1e-14)[:, :, None]
    pos = y @ basis.mT
    err = (p-y) @ basis.mT
    normal = p - (p @ basis.mT) @ basis
    radius = normal.norm(dim=-1)
    unit = normal / radius.clamp_min(1e-14)[:, :, None]
    direction = torch.nn.functional.one_hot(basis.square().sum(1).argmin(-1), d).double()[:, None]
    direction = torch.nn.functional.normalize(direction - (direction @ basis.mT) @ basis, dim=-1)
    unit = torch.where((radius > 1e-14)[:, :, None], unit, direction)
    # Interior smoothing only affects exactly zero or numerically negligible radii.
    r = radius.clamp_min(1e-10)
    design = torch.cat((-2*pos, torch.ones_like(pos[:, :, :1])), dim=2)
    target = err.mean(1)
    x = torch.cat((torch.zeros_like(target), r.mean(1,keepdim=True).square().clamp_min(1e-8)),1)
    diagonal = x.new_full((k+1,), 2.*k)
    diagonal[-1] = 0.
    def components(x):
        v = (design @ x.unsqueeze(-1)).squeeze(-1)
        s = v.clamp_min(1e-24).sqrt()
        f = k*(x[:, :-1]-target).square().sum(-1) + (s-r).square().sum(-1)
        return v,s,f
    for _ in range(36):
        v,s,f = components(x)
        grad = (design.mT @ (1-r/s).unsqueeze(-1)).squeeze(-1)
        grad[:, :-1] += 2*k*(x[:, :-1]-target)
        h = design.mT @ (design*(.5*r/s.pow(3)).unsqueeze(-1))
        h = h + torch.diag(diagonal+1e-12)
        direction_x = torch.linalg.solve(h, -grad.unsqueeze(-1)).squeeze(-1)
        dv = (design @ direction_x.unsqueeze(-1)).squeeze(-1)
        step = torch.where(dv<0, -.99*v/dv, torch.inf).amin(1).clamp(max=1.)
        descent = (grad*direction_x).sum(-1)
        if (-descent).max().item()<1e-18:
            break
        for _ in range(20):
            trial = x+step[:,None]*direction_x
            nv,_,nf = components(trial)
            accept = (nv.amin(1)>0) & (nf<=f+1e-4*step*descent+1e-15)
            if accept.all():
                break
            step = torch.where(accept, step, step/2)
        x = torch.where(accept[:,None],trial,x)
    _,s,_ = components(x)
    q = y + (x[:,None,:-1] @ basis) + s[:,:,None]*unit
    return (origin+scale*q).to(pred)


def joint_loss(p,y,mode):
    e = p-y
    if mode=='point':
        return e.square().mean()
    if mode=='foreign':
        # Keep every action aligned with its own outcome, break common pose.
        p,y = [torch.stack([x[:,i].roll(i,0) for i in range(x.shape[1])],1) for x in (p,y)]
        e = p-y
    q = shared_projection(p,y)
    if mode=='full':
        return geometry_gradient_loss(p,y,q)
    if mode=='scale':
        weight=(p.detach()-q).norm(dim=-1)/e.detach().norm(dim=-1).clamp_min(1e-12)
        return (weight*e.square().mean(-1)).mean()
    return (e-(q-y).detach()).square().mean()


def geometry_gradient_loss(p,y,q):
    """Envelope derivative as the attained goal span moves with the encoder."""
    p,y,q=p.double(),y.double(),q.double()
    e=p-y
    default=(e-(q-y).detach()).square().mean((1,2))
    chords=(y[:,:-1]-y[:,-1:]).mT
    sv=torch.linalg.svdvals(chords.detach())
    good=sv[:,-1]>1e-7*sv[:,0]+1e-12
    if not good.any():
        return default.mean()
    origin=y[good].mean(1,keepdim=True)
    basis,_=torch.linalg.qr(chords[good],mode='reduced')
    loc=(y[good]-origin)@basis
    tangent=e[good]@basis
    vec=p[good]-origin
    radius=(vec-(vec@basis)@basis.mT).norm(dim=-1)
    with torch.no_grad():
        qt=q[good]-origin
        move=((q[good]-y[good])@basis).mean(1,keepdim=True)
        rsq=(qt-(qt@basis)@basis.mT).square().sum(-1)
        common=(rsq+2*(loc*move).sum(-1)).mean(1,keepdim=True)
    s2=common-2*(loc*move).sum(-1)
    interior=s2.detach().amin(1)>1e-18
    val=((tangent-move).square().sum(-1)+(radius-s2.clamp_min(1e-18).sqrt()).square()).mean(1)/p.shape[-1]
    return default.masked_scatter(good,torch.where(interior,val,default[good])).mean()
