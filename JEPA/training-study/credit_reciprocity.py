"""Test whether an action-blind backward signal transfers beyond a symmetric quadratic metric."""
import json
import sys
import numpy as np
import torch
from forecast_rotation import training_data,branch
from history_chord_credit import unit,dot
from method_pilot import HERE,SEEDS,model_for
from terminal_credit_step import contrast
from trace_offset import test_sets


def signals(m,h,prev,real,cmd,y):
    n,k=cmd.shape[:2]
    with torch.no_grad():
        mid=m.predict(h,m.action_encoder(prev))[:,-1]
        raw=torch.cat((prev.repeat_interleave(k,0),cmd.flatten(0,1)[:,None]),1)
        a=m.action_encoder(raw)
    x=mid.repeat_interleave(k,0).requires_grad_()
    p=m.predict(torch.cat((h.repeat_interleave(k,0),x[:,None]),1),a)[:,-1]
    grad=torch.autograd.grad(p,x,(p.detach()-y.flatten(0,1))*(2/p.shape[-1]))[0]
    return mid,(mid-real).double(),grad.reshape(n,k,-1).double()


def fit(r,g,strength,kind):
    # Every model includes the same free intercept.
    r0,g0=r.mean(0),g.mean(0)
    x,y=r-r0,g-g0
    vals,v=torch.linalg.eigh(x.T@x)
    lam=strength*vals.mean()
    b=v.T@(x.T@y)@v
    c=vals.clamp_min(0)+lam
    if kind=='symmetric':
        w=(b+b.T)/(c[:,None]+c[None,:])
    else:
        w=b/c[:,None]
    w=v@w@v.T
    return w,g0-r0@w


def select(r,g,idx,val,kind):
    def flatten(t,i):
        return t[i].flatten(0,1)
    x,y=flatten(r,idx),flatten(g,idx)
    choices=[]
    for strength in (.1,1.,10.,100.):
        w,b=fit(x,y,strength,kind)
        err=(flatten(r,val)@w+b-flatten(g,val)).square().mean()
        choices.append((float(err),w,b,strength))
    _,w,b,strength=min(choices,key=lambda v:v[0])
    return w,b,strength


def estimates(r,sym,free):
    w,b,_=free
    s=(w+w.T)/2
    k=(w-w.T)/2
    torch.testing.assert_close(dot(r,r@k),torch.zeros_like(r[:,:1]),rtol=0,atol=1e-11)
    sw,sb,_=sym
    return {'free':r@w+b,'mirror':r@(s-k)+b,'symmetric':r@sw+sb,'remove':r@s+b}


def fixed_step(g,r,est):
    ra=unit(r)[:,None]
    radial=dot(g,ra)*ra
    tangent=g-radial
    # The estimated mean is an independent direction vote. A zero estimate makes no change.
    hint=est[:,None]-dot(est[:,None],ra)*ra
    direction=unit(unit(tangent)+unit(hint))
    d=radial+tangent.norm(dim=-1,keepdim=True)*direction
    torch.testing.assert_close(d.norm(dim=-1),g.norm(dim=-1),rtol=2e-6,atol=1e-10)
    return d


def simple_transfer(model,tests,rs,gs,ids,maps):
    results={}
    for tag,(_,h,pre,cmd,y,_) in tests.items():
        _,r,g=signals(model,h[:,:2],pre,h[:,2],cmd,y)
        mean=g.mean(1)
        held=(g.sum(1,keepdim=True)-g)/(g.shape[1]-1)
        rad=unit(r)[:,None]
        fixed=dot(g,rad)*rad
        tan=g-fixed
        oracle=fixed+tan.norm(dim=-1,keepdim=True)*unit(held-dot(held,rad)*rad)
        def gain(q):
            return (dot(q-g,held)/g.norm(dim=-1,keepdim=True).clamp_min(1e-20)*r.norm(dim=-1)[:,None,None]).mean((1,2)).numpy()
        room=gain(oracle)
        scores={}
        for seed,(sym,_) in zip(SEEDS,maps):
            fit_ids=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))[:80]
            r0=rs[fit_ids].flatten(0,1).mean(0)
            g0=gs[fit_ids].flatten(0,1).mean(0)
            w,b,_=sym
            ev,v=torch.linalg.eigh(w)
            pos=(v*ev.clamp_min(0))@v.T
            for key,hint in [('mean',g0.expand_as(r)),('symmetric',r@w+b),
                             ('positive',(r-r0)@pos+g0),('no_intercept',r@w)]:
                step=fixed_step(g,r,hint)
                scores.setdefault(key,[]).append(gain(step))
        avg={k:np.mean(v,axis=0) for k,v in scores.items()}
        results[tag]={k:contrast(room,v,np.zeros_like(room)) for k,v in avg.items()}
        results[tag]['symmetric_over_mean']=contrast(room,avg['symmetric'],avg['mean'])
        results[tag]['symmetric_over_positive']=contrast(room,avg['symmetric'],avg['positive'])
    return results


def run(task,simple=False):
    tests=test_sets(task,set())
    ids,z,u=training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in tests.values())
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    rs,gs=[],[]
    for t in range(3):
        _,r,g=signals(model,z[:,t:t+2],u[:,t:t+2],z[:,t+2],u[:,t+2:t+3],z[:,t+3:t+4])
        rs.append(r)
        gs.append(g[:,0])
    rs,gs=torch.stack(rs,1),torch.stack(gs,1)
    maps=[]
    for seed in SEEDS:
        perm=torch.randperm(len(rs),generator=torch.Generator().manual_seed(seed))
        maps.append([select(rs,gs,perm[:80],perm[80:],kind) for kind in ('symmetric','free')])
    if simple:
        out=simple_transfer(model,tests,rs,gs,ids,maps)
        (HERE/f'credit-simple-transfer-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,out['shared'],flush=True)
        return
    out={'train':ids.tolist(),'seeds':list(SEEDS),'penalties':[[m[2] for m in pair] for pair in maps],'tests':{}}
    for tag,(testids,h,pre,cmd,y,_) in tests.items():
        n,k=cmd.shape[:2]
        mid,r,g=signals(model,h[:,:2],pre,h[:,2],cmd,y)
        goal=g.mean(1)
        ref=(goal.square().sum(-1)).numpy()
        diffs,steps={},{}
        for sym,free in maps:
            est=estimates(r,sym,free)
            for key,q in est.items():
                diffs.setdefault(key,[]).append((goal-q).square().sum(-1).numpy())
            dirs={key:fixed_step(g,r,q) for key,q in est.items() if key in ('free','symmetric','mirror')}
            dirs.update(ordinary=g,base=torch.zeros_like(g))
            eye=~torch.eye(k,dtype=torch.bool)
            for key,d in dirs.items():
                losses=[]
                for i in range(0,n,8):
                    sl=slice(i,i+8)
                    zmid=mid[sl,None]-.1*r[sl,None].norm(dim=-1,keepdim=True).float()*unit(d[sl]).float()
                    with torch.no_grad():
                        p=branch(model,h[sl].repeat_interleave(k,0),pre[sl].repeat_interleave(k,0),
                                 cmd[sl].repeat_interleave(k,0),zmid.flatten(0,1))
                    err=(p.reshape(-1,k,k,y.shape[-1]).double()-y[sl,None].double()).square().mean(-1)
                    losses.extend(err[:,eye].mean(1).tolist())
                steps.setdefault(key,[]).append(losses)
        errs={k:np.mean(v,axis=0) for k,v in diffs.items()}
        vals={k:np.mean(v,axis=0) for k,v in steps.items()}
        out['tests'][tag]={'ids':testids,'vs_zero':{k:contrast(ref,ref,v) for k,v in errs.items()},
                'vs_symmetric':contrast(ref,errs['symmetric'],errs['free']),
                'vs_mirror':contrast(ref,errs['mirror'],errs['free']),
                'steps':{k:contrast(vals['base'],v,vals['free']) for k,v in vals.items()}}
    (HERE/f'credit-reciprocity-{task}.json').write_text(json.dumps(out,allow_nan=False))
    q=out['tests']['shared']
    print(task,q['vs_symmetric'],q['vs_mirror'],q['steps']['ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in (s for s in sys.argv[1:] if s!='--simple'):
        run(name,'--simple' in sys.argv)
