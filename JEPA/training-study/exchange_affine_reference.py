"""Solve the intermediate-exchange objective exactly for a fitted affine reader."""
import json
import numpy as np
import torch
from numpy.linalg import solve

from method_pilot import HERE
from protected_pixels import resize
from witness_switch import pair_metrics


def colors(raw):
    # Fit the palette and its metric using training poses only. Each image is
    # described by color mass and its first and second positional moments.
    sample=raw[:64:2,:,::2,::4,::4].reshape(-1,3).astype(int)//16
    code=sample@np.array([256,16,1])
    counts=np.bincount(code,minlength=4096)
    bins=np.indices((16,16,16)).reshape(3,-1).T
    idx=[int(counts.argmax())]
    distance=np.full(len(bins),np.inf)
    for _ in range(11):
        distance=np.minimum(distance,((bins-bins[idx[-1]])**2).sum(-1))
        idx.append(int((np.sqrt(counts)*distance).argmax()))
    palette=bins[idx]*16+7.5
    key=((bins[:,None]*16+7.5-palette)**2).sum(-1).argmin(-1)
    axis=(np.arange(64)+.5)/32-1
    y,x=np.meshgrid(axis,axis,indexing='ij')
    moments=np.stack((np.ones_like(x),x,y,x*x,y*y,x*y)).reshape(6,-1)
    out=[]
    for frame in raw.reshape(-1,64,64,3):
        label=key[(frame.reshape(-1,3).astype(int)//16)@np.array([256,16,1])]
        values=np.array([np.bincount(label,weights=w,minlength=12) for w in moments]).T
        # A small mass prior prevents tiny color variations from dominating.
        values[:,1:]/=(values[:,:1]+4)
        values[:,0]/=4096
        out.append(values.flatten())
    z=np.array(out).reshape(*raw.shape[:3],-1)
    scale=z[:64].std((0,1,2)).clip(.02)
    return (z-z[:64].mean((0,1,2)))/scale


def append_constant(x):
    return np.concatenate((x,np.ones((*x.shape[:-1],1))),-1)


def solve_reference(z,u,dist,seed):
    d=z.shape[-1]
    x=z[:64,:,:-1].reshape(-1,d)
    a=u[:64].reshape(len(x),-1)
    y=z[:64,:,1:].reshape(-1,d)
    v=append_constant(np.c_[x,a])
    beta=solve(v.T@v+np.eye(v.shape[1])*2,v.T@(y-x))
    transition=np.eye(d)+beta[:d]
    g,rotation=np.linalg.eigh(transition@transition.T)
    g=g.clip(0)
    def read(state,command):
        return state+append_constant(np.concatenate((state,command),-1))@beta
    rng=np.random.default_rng(seed)
    random=rng.normal(size=(v.shape[1]-1,64))/np.sqrt(v.shape[1]-1)
    def design(state,command):
        inputs=np.concatenate((state,command),-1)
        return append_constant(np.concatenate((inputs,np.tanh(inputs@random)),-1))
    f=design(z[:64,:,:-1],u[:64])
    # Paired current and following predictions each use only factual past observations.
    left=f[:,:,:-1].reshape(-1,f.shape[-1])
    right=f[:,:,1:].reshape(left.shape)
    yl=(z[:64,:,1:-1]-z[:64,:,:-2]).reshape(-1,d)
    yr=(z[:64,:,2:]-z[:64,:,1:-1]).reshape(-1,d)
    delta=right-left
    target=yr-yl
    reader_error=(read(z[:64,:,1:-1],u[:64,:,1:])-z[:64,:,2:]).reshape(-1,d)
    base_y=yl@rotation
    # The two-step residual is e @ transition + reader_error.
    ex=(reader_error@transition.T)@rotation
    cov=left.T@left
    b=left.T@base_y
    dcov=delta.T@delta
    db=delta.T@(target@rotation)
    reg=np.eye(len(cov))*2
    arms={}
    def evaluate(step):
        state=z[64:,:1,0].repeat(6,1)
        scores={}
        for h in range(5):
            state=step(state,u[64:,:,h]) if h==0 else read(state,u[64:,:,h])
            goal=z[64:,:,h+1]
            def metric(s):
                return pair_metrics(((s[:,:,None]-goal[:,None])**2).mean(-1),dist[h+1])
            scores[str(h+1)]={'rollout':metric(state),'shuffle':metric(np.roll(state,1,axis=1))}
        return scores
    for mode in ('ordinary','center','direct','exchange'):
        cols=[]
        for j,eigen in enumerate(g):
            weight=1+eigen+float(mode=='center')*eigen
            dw=eigen if mode=='exchange' else float(mode=='direct')
            lhs=weight*cov+dw*dcov+reg
            rhs=weight*b[:,j]-left.T@ex[:,j]+dw*db[:,j]
            cols.append(solve(lhs,rhs))
        writer=np.stack(cols,1)@rotation.T
        error=left@writer-yl
        gradient=left.T@(error+(error@transition+reader_error)@transition.T)+2*writer
        if mode=='center':
            gradient+=left.T@(error@transition@transition.T)
        if mode in ('direct','exchange'):
            contrast=delta@writer-target
            gradient+=delta.T@(contrast@transition@transition.T if mode=='exchange' else contrast)
        assert np.linalg.norm(gradient)<1e-7*max(1.,np.linalg.norm(left.T@yl))
        arms[mode]=evaluate(lambda s,a:s+design(s,a)@writer)
    return arms


if __name__=='__main__':
    torch.set_num_threads(1)
    with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
        ids=f['groups']
        raw=resize(torch.from_numpy(f['frames'])).numpy()
        u=f['actions'].astype(float)
    with np.load(HERE/'short-fork-distances.npz') as f:
        np.testing.assert_array_equal(f['groups'],ids[64:])
        dist=f['dist']
    z=colors(raw)
    seeds={s:solve_reference(z,u,dist,s) for s in (117,941,2027)}
    (HERE/'exchange-affine-reference.json').write_text(json.dumps(
        dict(train=ids[:64].tolist(),test=ids[64:].tolist(),seeds=seeds),allow_nan=False))
