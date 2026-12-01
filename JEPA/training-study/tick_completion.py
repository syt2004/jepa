"""Complete weak action derivatives by temporal curvature, preserving the strong ones."""
import json
import numpy as np
import torch
from method_pilot import HERE,ROOT,model_for,panel
from tick_null_train import rollout
from trace_offset import test_sets
from witness_switch import pair_metrics
from action_plane_summary import summarize


def coordinates(w):
    d=w.shape[1]//5
    mean=torch.eye(d,dtype=w.dtype).repeat(1,5)/5**.5
    c=torch.linalg.svd(mean,full_matrices=True).Vh[d:].T
    gram=(w@c).T@(w@c)
    return c@torch.linalg.eigh(gram).eigenvectors


def completion(n,d,mode):
    # Column-vector form: known derivative is H P, missing columns are X N^T.
    # Minimize ||(H P + X N^T) D^T||. This makes H T the completed derivative.
    ident=torch.eye(n.shape[0],dtype=n.dtype)
    proj=ident-n@n.T
    if mode=='zero':
        return proj
    axis=torch.eye(5,dtype=n.dtype)
    if mode=='scramble':
        axis=axis[[0,3,1,4,2]]
    diff=torch.diff(axis,n=2,dim=0)
    op=torch.kron(diff.contiguous(),torch.eye(d,dtype=n.dtype))
    penalty=op.T@op
    # Tiny ridge fixes numerically weakly anchored modes only.
    inv=torch.linalg.pinv(n.T@penalty@n,hermitian=True,rcond=1e-8)
    return proj-proj@penalty@n@inv@n.T


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/f/task/'observations.npz') for f in ('prospective','timing','replication')]
    ids=np.concatenate([p[2] for p in parts])
    x,u=[torch.cat([p[j] for p in parts]).unfold(1,length,1).transpose(2,3).flatten(0,1)
         for j,length in ((0,4),(1,3))]
    d=u.shape[-1]//5
    m=model_for(task,d).eval().requires_grad_(False)
    w=m.action_encoder.patch_embed.weight.squeeze(-1).double()
    basis=coordinates(w)
    weak=basis[:,:basis.shape[1]//2]
    full=torch.eye(5*d,dtype=torch.double)
    ac=m.action_encoder(u)
    grids=test_sets(task,set(ids))
    if task=='cube':
        with np.load(HERE/'tick-null-cube-bank.npz') as f:
            y=torch.from_numpy(f['y']).flatten(1,2)
            opts=torch.from_numpy(f['u'])[None].expand(len(y),-1,-1)
            grids['null']=(f['ids'].tolist(),torch.from_numpy(f['h']),torch.from_numpy(f['pre']),opts,y,f['dist'])
    out={'panels':{},'fit_ids':ids.tolist(),'gains':{}}
    for mode in ('native','zero','curvature','scramble'):
        tr=full if mode=='native' else completion(weak,d,mode)
        # Only change the block being scored. Preserve previously executed controls.
        def apply(raw,scale):
            end=raw[:,-1].double()
            direction=end@(tr-full).T
            # An intervention cannot move further than the original weak component's norm.
            cap=(end@weak).norm(dim=-1,keepdim=True)/direction.norm(dim=-1,keepdim=True).clamp_min(1e-14)
            last=end+scale*direction*cap.clamp(max=1.)
            return torch.cat((raw[:,:-1],last[:,None].float()),1)
        risks={}
        for scale in (0.,.125,.25,.5,1.):
            _,q=rollout(m,x[:,:2],m.action_encoder(apply(u,scale)))
            risks[scale]=float((q-x[:,3]).square().mean())
        alpha=min(risks,key=risks.get)
        out['gains'][mode]={'alpha':alpha,'risks':risks}
        for tag,(test,h,pre,opts,y,dist) in grids.items():
            assert set(ids).isdisjoint(test)
            k=y.shape[1]
            raw=torch.cat((pre.repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1)
            records={}
            for selected,scale in [('unit',1.),('cal',alpha)]:
                _,q=rollout(m,h[:,:2].repeat_interleave(k,0),m.action_encoder(apply(raw,scale)))
                p=q.reshape_as(y).double()
                y=y.double()
                cost=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
                rec={'physical':pair_metrics(cost,dist)}
                if tag=='null':
                    delta=p[:,1::4]-p[:,::4]
                    truth=y[:,1::4]-y[:,::4]
                    v=dist[:,np.arange(0,24,4),np.arange(1,24,4)]>.01
                    sign=torch.where(delta.abs().amax(-1)>1e-5,(delta*truth).sum(-1).sign(),0.)
                    rec['assignment']={'correct':(((1+sign.numpy())/2)*v).sum(1).tolist(),'trials':v.sum(1).tolist()}
                    rec['energy']=truth.square().sum((1,2)).tolist()
                    rec['error']=(delta-truth).square().sum((1,2)).tolist()
                records[selected]=rec
            out['panels'].setdefault(tag,{})[mode]=records
    for tag,arms in out['panels'].items():
        out.setdefault('score',{})[tag]={key:{k:summarize({m:[v[key][k]] for m,v in arms.items()},'native')
            for k in (('physical','assignment') if tag=='null' else ('physical',))} for key in ('cal','unit')}
    (HERE/f'tick-completion-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for t in ('cube','reacher','pusht','tworooms'):
        run(t)
