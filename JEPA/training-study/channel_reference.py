"""Separate changes in the units of latent prediction from changes in dynamics."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,SEEDS,model_for
from protected_pixels import images,resize,make_model,SIGReg
from data import read
from witness_switch import pair_metrics
from action_plane_summary import summarize
from prefix_news_probe import ratios


def prepare(task):
    with np.load(HERE/f'tick-pixels-{task}.npz') as z:
        test=z['ids']
        bank=tuple(torch.from_numpy(z[k]) for k in ('h','pre','u','goal','physical'))
    rng=np.random.default_rng(40617)
    if task=='pusht':
        with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
            rows=rng.choice(np.flatnonzero(~np.isin(f['groups'],test)),88,replace=False)
            ids=f['groups'][rows]
            x=f['frames'][rows,0]
            u=f['actions'][rows,0]
    else:
        def select(lengths):
            return rng.choice(np.flatnonzero((lengths>=26)&~np.isin(np.arange(len(lengths)),test)),88,replace=False)
        x,raw,_,_,ids,_,_=read(task,episode_selector=select,episode_limit=256,anchor_frames=True)
        with np.load(ROOT/'prospective'/task/'observations.npz') as f:
            u=((raw-f['mean'])/f['sd']).reshape(len(ids),5,-1).astype(np.float32)
    assert len(set(ids))==88 and set(ids).isdisjoint(test)
    return torch.from_numpy(x),torch.from_numpy(u).float(),ids,test,bank


def reference(w,h,attached):
    d=h.detach().flatten(0,-2).double().var(0,unbiased=False)
    w=w.double() if attached else w.detach().double()
    return (w*d)@w.T


def price(err,cov):
    chol=torch.linalg.cholesky(cov)
    x=torch.linalg.solve_triangular(chol,err.reshape(-1,err.shape[-1]).double().T,upper=False)
    return x.square().mean()


def checks(w,h,err):
    w,h,err=w.detach().double(),h.detach().double(),err.detach().double()
    dim=w.shape[0]
    t=torch.eye(dim,dtype=w.dtype,requires_grad=True)
    def loss(t,attached):
        return price(err@t.T,reference(t@w,h,attached))
    a,b=loss(t,True),loss(t,False)
    torch.testing.assert_close(a,b)
    g=torch.autograd.grad(a,t)[0]
    gd=torch.autograd.grad(b,t)[0]
    scales=torch.linspace(.5,1.5,dim,dtype=w.dtype)
    changed=loss(torch.diag(scales),True)
    torch.testing.assert_close(changed,a,rtol=1e-8,atol=1e-12)
    assert g.norm()<1e-7*gd.norm()
    return {'forward_relative_drift':float((changed/a-1).detach()),
            'attached_over_detached_gauge_gradient':float(g.norm()/gd.norm())}


def local_error(model,h,ac):
    z=model.projector.net[-1](h)
    return model.predict(z[:,:3],ac[:,:3])-z[:,1:4]


def native(task,px,u,ids):
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    with torch.no_grad():
        h=[]
        for batch in px[:,:4].flatten(0,1).split(12):
            cls=model.encoder(images(batch[:,None])[:,0],interpolate_pos_encoding=True).last_hidden_state[:,0]
            h.append(model.projector.net[:-1](cls))
        h=torch.cat(h).reshape(len(px),4,-1)
        ac=model.action_encoder(u[:,:3])
        w0=model.projector.net[-1].weight.clone().double()
        baseline=local_error(model,h[64:],ac[64:]).double()
        d=h[:64].flatten(0,1).double().var(0,unbiased=False)
        c=(w0*d)@w0.T
    out={'ids':ids.tolist(),'identity':checks(w0,h[:64],baseline),'updates':{}}
    heads=[model.projector.net[-1],model.pred_proj.net[-1]]
    init=[{k:v.clone() for k,v in l.state_dict().items()} for l in heads]
    reg=SIGReg(num_proj=128)
    for seed in SEEDS:
        for head,params in zip(heads,init):
            head.load_state_dict(params)
            head.requires_grad_(True)
        opt=torch.optim.AdamW([p for l in heads for p in l.parameters()],lr=5e-5,weight_decay=.001)
        gen=torch.Generator().manual_seed(seed)
        for step in range(16):
            ix=torch.randperm(64,generator=gen)[:16]
            z=heads[0](h[ix])
            err=model.predict(z[:,:3],ac[ix])-z[:,1:]
            torch.manual_seed(seed*139+step)
            loss=err.square().mean()+.09*reg(z.transpose(0,1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for l in heads for p in l.parameters()],1.)
            opt.step()
            if step in (0,15):
                with torch.no_grad():
                    w=heads[0].weight.double()
                    a=torch.linalg.solve(c,((w*d)@w0.T).T).T
                    actual=local_error(model,h[64:],ac[64:]).double()
                    fixed=torch.linalg.solve(a,actual.flatten(0,1).T).T.reshape_as(actual)
                    sq=lambda v:v.square().mean((1,2)).tolist()
                    out['updates'].setdefault(str(step+1),[]).append({'raw':sq(actual),'fixed':sq(fixed),'base':sq(baseline),
                        'cond':float(torch.linalg.cond(a)),
                        'rowspace_change':float(((w-a@w0)*d.sqrt()).norm()/((w-w0)*d.sqrt()).norm())})
    for step,records in out['updates'].items():
        base,raw,fixed=[np.mean([s[k] for s in records],0) for k in ('base','raw','fixed')]
        out.setdefault('summary',{})[step]={name:ratios(100*diff,base) for name,diff in
                [('measured',base-raw),('old_units',base-fixed),('units_only',fixed-raw)]}
    (HERE/f'channel-reference-native-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,'native',out['summary']['16'],flush=True)


@torch.no_grad()
def evaluate(m,bank):
    h,pre,options,goal,phys=bank
    def encode(x):
        shape=x.shape[:2]
        z=torch.cat([m.encode({'pixels':images(v[:,None])})['emb'][:,0] for v in x.flatten(0,1).split(48)])
        return z.reshape(*shape,-1)
    m.eval()
    z,y=encode(h),encode(goal)
    n,k=y.shape[:2]
    mid=m.predict(z,m.action_encoder(pre))[:,-1:]
    ctx=torch.cat((z,mid),1).repeat_interleave(k,0)
    act=torch.cat((pre.repeat_interleave(k,0),options.repeat(n,1)[:,None]),1)
    pred=m.predict(ctx,m.action_encoder(act))[:,-1].reshape_as(y)
    c=(pred.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
    return pair_metrics(c.numpy(),phys.numpy())


def scratch(task,px,u,ids,test,bank):
    x=resize(px)
    reg=SIGReg(num_proj=128)
    rows={}
    out={'train':ids[:64].tolist(),'held':test.tolist(),'seeds':list(SEEDS),'steps':48,'loss':{}}
    for seed in SEEDS:
        for mode in ('ordinary','fixed_gradient','attached'):
            torch.manual_seed(seed)
            m=make_model(u.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed+791)
            record=[]
            for j in range(48):
                m.train()
                ix=torch.randperm(64,generator=gen)[:12]
                tt=torch.randint(3,(12,1),generator=gen)+torch.arange(4)
                im=images(x[ix[:,None],tt])
                cls=m.encoder(im.flatten(0,1),interpolate_pos_encoding=True).last_hidden_state[:,0]
                hidden=m.projector.net[:-1](cls)
                w=m.projector.net[-1]
                z=w(hidden).reshape(len(ix),4,-1)
                pred=m.predict(z[:,:3],m.action_encoder(u[ix[:,None],tt[:,:3]]))
                err=pred-z[:,1:]
                euc=err.square().mean()
                c=reference(w.weight,hidden,mode=='attached')
                relative=price(err,c)
                if j==0:
                    scale=(euc/relative).detach()
                primary=euc if mode=='ordinary' else relative*scale
                torch.manual_seed(seed*139+j)
                objective=primary+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if j in (0,15,47):
                    record.append([float(euc.detach()),float(primary.detach()),float(torch.linalg.cond(c.detach()))])
            rows.setdefault(mode,[]).append(evaluate(m,bank))
            out['loss'].setdefault(mode,[]).append(record)
    out['results']={k:summarize(rows,k) for k in ('ordinary','fixed_gradient')}
    (HERE/f'channel-reference-scratch-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,'scratch',out['results']['ordinary']['attached'],out['results']['fixed_gradient']['attached'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if not s.startswith('--')):
        px,u,ids,test,bank=prepare(task)
        if '--scratch-only' not in sys.argv:
            native(task,px,u,ids)
        if '--native-only' not in sys.argv:
            scratch(task,px,u,ids,test,bank)
