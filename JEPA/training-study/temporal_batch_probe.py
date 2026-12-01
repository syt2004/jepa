"""Change one unobserved frame; check whether an earlier LeWM forecast identifies it through BN."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

from method_pilot import HERE, ROOT, model_for
from choice_pixels import images
from data import read


def collect(task):
    cache = HERE/f'temporal-batch-features-{task}.npz'
    if cache.exists():
        with np.load(cache) as f:
            dim=int(f['action_dim'])
            return (model_for(task,dim).eval().requires_grad_(False),torch.from_numpy(f['cls']),
                    torch.from_numpy(f['action']),f['ids'])
    def select(lengths):
        rng = np.random.default_rng(2347)
        eligible = np.flatnonzero(lengths >= 26)
        return rng.choice(eligible,144,replace=False)
    if task=='pusht':
        with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
            rng = np.random.default_rng(2347)
            ng = len(f['groups'])
            rows = np.r_[np.arange(ng),rng.choice(ng,144-ng,replace=False)]
            cols = np.r_[np.zeros(ng,int),np.ones(144-ng,int)]
            perm = rng.permutation(len(rows))
            rows,cols = rows[perm],cols[perm]
            x,ids = f['frames'][rows,cols,:5],f['ids'][rows,cols]
            act = torch.from_numpy(f['actions'][rows,cols]).float()
    else:
        x,raw,_,_,ids,_,_ = read(task,episode_selector=select,episode_limit=384,
                                  pixel_offsets=[0,5,10,15,20])
        with np.load(ROOT/'prospective'/task/'observations.npz') as f:
            act = torch.from_numpy(((raw-f['mean'])/f['sd']).astype('float32')).reshape(len(ids),5,-1)
    model = model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
    moments = []
    frames = torch.from_numpy(x).flatten(0,1)
    for batch in frames.split(8):
        rgb = images(batch[:,None])[:,0]
        moments.append(model.encoder(rgb,interpolate_pos_encoding=True).last_hidden_state[:,0])
    cls=torch.cat(moments).reshape(len(ids),5,-1)
    encoded=model.action_encoder(act)
    np.savez(cache,cls=cls.numpy(),action=encoded.numpy(),ids=ids,action_dim=act.shape[-1]//5)
    return model,cls,encoded,ids


def heads(head,x,policy):
    b,t,d = x.shape
    a,bn,nonlinear,end = head.net
    value = a(x)
    if policy=='pooled':
        norm = F.batch_norm(value.flatten(0,1),None,None,bn.weight,bn.bias,True,0.,bn.eps).reshape_as(value)
    elif policy=='slot':
        norm = torch.stack([F.batch_norm(value[:,j],None,None,bn.weight,bn.bias,True,0.,bn.eps)
                            for j in range(t)],1)
    elif policy=='frozen':
        norm = bn(value.flatten(0,1)).reshape_as(value)
    else:
        raise ValueError(policy)
    return end(nonlinear(norm))


@torch.no_grad()
def run(task):
    m,cls,action,ids = collect(task)
    assert len(set(ids))==len(ids)
    print(task,'encoded',len(ids),flush=True)
    def forward(seq,act,mode):
        z = heads(m.projector,seq,mode)
        p = heads(m.pred_proj,m.predictor(z[:,:3],act[:,:3]),mode)
        return z,p
    out = {'ids':ids.tolist(),'batch':{}}
    for bs in (8,128):
        cases = []
        for case in range(16):
            ix = (torch.arange(bs)+case*7)%len(ids)
            seq,act = cls[ix,:4],action[ix]
            for t in (2,3):
                for mode in ('pooled','slot','frozen'):
                    z,p = forward(seq,act,mode)
                    target = z[0,t].double()
                    original = p[0,t-1].double()
                    for kind in ('neighbor','other','exchange'):
                        changed=seq.clone()
                        if kind=='neighbor':
                            changed[0,t] = cls[ix[0],t+1]
                        else:
                            changed[0,t] = seq[1,t]
                            if kind=='exchange':
                                changed[1,t] = seq[0,t]
                        _,next_p = forward(changed,act,mode)
                        delta = original-next_p[0,t-1].double()
                        # Both alternatives are expressed with the original batch's fixed frame-of-reference.
                        # Replacing the activation after computing moments lets us evaluate the donor in that frame.
                        lin,bn,nonline,end=m.projector.net
                        raw=lin(seq)
                        stat=raw.flatten(0,1) if mode=='pooled' else raw[:,t]
                        if mode=='frozen':
                            other=m.projector(changed[0,t:t+1])[0].double()
                        else:
                            val=(lin(changed[0,t])-stat.mean(0))*torch.rsqrt(stat.var(0,unbiased=False)+bn.eps)
                            other=end(nonline(val*bn.weight+bn.bias)).double()
                        truth=target-other
                        err=(original-target).square().mean()
                        sign=(delta*truth).mean()
                        cases.append(dict(episode=int(ids[ix[0]]),t=t,mode=mode,kind=kind,
                                          delta=float(delta.square().mean()),truth=float(truth.square().mean()),
                                          err=float(err),cross=float(sign),max_abs=float(delta.abs().max())))
        out['batch'][str(bs)] = cases
        (HERE/f'temporal-batch-probe-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,bs,'complete',flush=True)


if __name__ == '__main__':
    torch.set_num_threads(3)
    for name in sys.argv[1:] or ('cube','reacher','pusht','tworooms'):
        run(name)
