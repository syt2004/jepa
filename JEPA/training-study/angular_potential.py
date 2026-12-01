"""Estimate a quadratic potential from directional labels on equal-error spheres."""
import torch
from torch.nn.functional import normalize
from action_gradient_transfer import gradients
from method_pilot import ROOT, panel


def project(v, unit):
    return v - (v*unit).sum(-1,keepdim=True)*unit


def estimate(e, label, ridge):
    unit = normalize(e,dim=1)
    dim = e.shape[1]
    ident = torch.eye(dim,dtype=e.dtype)
    def symmetric(a):
        return (a+a.T)*.5-ident*(a.trace()/dim)
    penalty = ridge*e.square().sum()/dim
    def normal(a):
        return symmetric(e.T @ project(e@a,unit)) + penalty*a
    b = symmetric(e.T @ project(label,unit))
    a = torch.zeros_like(b)
    residual = b.clone()
    search = residual.clone()
    initial = residual.square().sum()
    for _ in range(100):
        norm = residual.square().sum()
        if norm <= 1e-12*initial:
            break
        result = normal(search)
        alpha = norm/(search*result).sum().clamp_min(1e-32)
        a += alpha*search
        residual -= alpha*result
        search = residual + residual.square().sum()/norm * search
    assert (normal(a)-b).norm() <= .005*b.norm()+1e-10
    return a


def fit(task,model):
    data = [panel(task,ROOT/name/task/'observations.npz') for name in ('prospective','timing','replication')]
    z,raw = [torch.cat([p[i] for p in data]) for i in (0,1)]
    episode_ids = [int(x) for p in data for x in p[2]]
    assert len(set(episode_ids)) == len(z)
    x = z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u = raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    with torch.no_grad():
        p = model.predict(x[:,:2],model.action_encoder(u[:,:2]))[:,-1]
    e = (p-x[:,2]).double()
    g,_ = gradients(model,x[:,:3],u[:,:2],u[:,2:3],p,x[:,3:4])
    g = g[:,0]
    perm = torch.randperm(len(z),generator=torch.Generator().manual_seed(117))
    train,cal = [(3*idx[:,None]+torch.arange(3)).flatten() for idx in (perm[:80],perm[80:])]
    unit = normalize(e[cal],dim=1)
    def select(labels):
        options = {}
        for ridge in (.1,1.,10.):
            a = estimate(e[train],labels,ridge)
            risk = project(e[cal]@a-g[cal],unit).square().mean()
            options[ridge]=(float(risk),a)
        ridge = min(options,key=lambda key:options[key][0])
        return options[ridge][1],ridge
    matrix,ridge = select(g[train])
    shuffle,wrong_ridge = select(g[train].reshape(-1,3,g.shape[-1]).roll(1,0).reshape_as(g[train]))
    gram = e[train].T@e[train]
    coef = torch.linalg.solve(gram+ridge*gram.trace()/len(gram)*torch.eye(len(gram)),e[train].T@g[train])
    return set(episode_ids),matrix,shuffle,coef,g[train].mean(0),[ridge,wrong_ridge]


def rotations(e, g):
    """Fit on the other half of the logs, keeping each example's radial force and gradient norm."""
    unit = normalize(e,dim=1)
    tangent = project(g,unit)
    changes = {key:torch.zeros_like(g) for key in ('matched','wrong','linear')}
    halves = torch.arange(len(e)).tensor_split(2)
    for source,dest in (halves,halves[::-1]):
        ex,gy = e[source],g[source]
        gram = ex.T@ex
        eye = torch.eye(len(gram),dtype=e.dtype)
        maps = dict(matched=estimate(ex,gy,1.),wrong=estimate(ex,gy.roll(1,0),1.),
                    linear=torch.linalg.solve(gram+eye*gram.trace()/len(gram),ex.T@gy))
        original = tangent[dest]
        for key,a in maps.items():
            prior = project(e[dest]@a,unit[dest])
            direction = normalize(original,dim=1)+normalize(prior,dim=1)
            use = (direction.norm(dim=1)>1e-10) & (prior.norm(dim=1)>1e-10)
            rotated = normalize(direction,dim=1)*original.norm(dim=1,keepdim=True)
            replacement = torch.where(use[:,None],rotated,original) - original
            changes[key][dest] = replacement
            torch.testing.assert_close((replacement*unit[dest]).sum(1),torch.zeros_like(use,dtype=e.dtype),atol=1e-8,rtol=0)
            torch.testing.assert_close((g[dest]+replacement).norm(dim=1),g[dest].norm(dim=1))
    return changes
