"""Measure the cross-episode rotational gradient and train an interface under the native two-step loss."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data,branch,score
from method_pilot import HERE,SEEDS,model_for
from trace_offset import test_sets
from action_plane_summary import summarize


def make_rotation(raw,kind):
    if kind=='linear':
        return torch.eye(len(raw),dtype=raw.dtype)+raw
    skew=(raw-raw.T)/2
    eye=torch.eye(len(raw),dtype=raw.dtype)
    return torch.linalg.solve(eye-skew/2,eye+skew/2)


def moments(m,z,u):
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    ac=m.action_encoder(u.unfold(1,3,1).transpose(2,3).flatten(0,1)).detach()
    p=m.predict(x[:,:2],ac[:,:2])[:,-1].detach().requires_grad_()
    v=(p-x[:,1]).detach().double()
    q=m.predict(torch.cat((x[:,:2],p[:,None]),1),ac)[:,-1]
    g,=torch.autograd.grad(q,p,x[:,3]-q.detach())
    local=(x[:,2]-p.detach()).double()
    future=g.double()
    # Inner product of two skew parts of outer products; average time windows within an episode.
    def gram(a,b):
        vals=.5*((v@v.T)*(a@b.T)-(v@b.T)*(a@v.T))
        return vals.reshape(len(z),3,len(z),3).mean((1,3))
    self_local,self_future,cross=gram(local,local),gram(future,future),gram(local,future)
    def off_diag(g):
        return (g.sum()-g.trace())/(len(g)*(len(g)-1))
    def report(rows):
        a,b,c=(v[rows][:,rows] for v in (self_local,self_future,cross))
        den=(a.diag().mean()*b.diag().mean()).sqrt()
        return torch.stack((off_diag(a)/a.diag().mean(),off_diag(b)/b.diag().mean(),off_diag(c)/den))
    all_ids=torch.arange(len(z))
    point=report(all_ids)
    jk=torch.stack([report(all_ids[all_ids!=i]) for i in all_ids])
    se=((len(z)-1)/len(z)*(jk-jk.mean(0)).square().sum(0)).sqrt()
    return {k:[float(a),float(a-1.96*s),float(a+1.96*s)] for k,a,s in zip(('within_middle','within_future','cross'),point,se)}


def run(task):
    diagnostic=json.loads((HERE/f'forecast-rotation-{task}.json').read_bytes())
    tests=test_sets(task,set())
    ids,z,u=training_data(task,set())
    kept=np.isin(ids,diagnostic['train_pool'])
    ids,z,u=ids[kept],z[kept],u[kept]
    assert ids.tolist()==diagnostic['train_pool']
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    ac=m.action_encoder(u).detach()
    head=m.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    out={'moments':moments(m,z,u),'seeds':{},'steps':32}
    measures={k:{} for k in tests}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(z),generator=gen)
        fit=perm[:int(.6*len(perm))]
        assert ids[fit].tolist()==diagnostic['seed'][str(seed)]['fit']
        batches=[(fit[torch.randperm(len(fit),generator=gen)[:12]],torch.randint(3,(12,1),generator=gen)+torch.arange(4)) for _ in range(32)]
        row={}
        for kind in ('ordinary','reuse','linear','terminal','fit_middle'):
            head.load_state_dict(init)
            head.requires_grad_(True)
            d=z.shape[-1]
            raw=torch.zeros(d,d,requires_grad=True)
            opt=torch.optim.AdamW([{'params':head.parameters(),'lr':5e-5},
                                  {'params':[raw],'lr':2e-4}],weight_decay=.001)
            for ix,t in batches:
                x=z[ix[:,None],t]
                a=ac[ix[:,None],t[:,:3]]
                r=make_rotation(raw,kind)
                teacher=m.predict(x[:,:3],a)
                p=teacher[:,1]
                v=p-x[:,1]
                read=x[:,1]+v@r if kind in ('reuse','linear') else p
                q=m.predict(torch.cat((x[:,:2],read[:,None]),1),a)[:,-1]
                if kind=='terminal':
                    q=p+(q-p)@r
                base=(teacher-x[:,1:]).square().mean()+(q-x[:,3]).square().mean()
                if kind=='fit_middle':
                    # Identical ordinary predictor updates, train the interface from the local target only.
                    base=base+(x[:,1]+v.detach()@r-x[:,2]).square().mean()
                opt.zero_grad()
                base.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
            with torch.no_grad():
                r=make_rotation(raw,kind)
                if kind!='linear':
                    torch.testing.assert_close(r@r.T,torch.eye(d),atol=3e-6,rtol=1e-5)
                row[kind]={'matrix_move':float((r-torch.eye(d)).norm()),'head_move':float((head.weight-init['weight']).norm())}
                for tag,(_,h,pre,commands,y,phys) in tests.items():
                    p=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
                    anchor=h[:,1]
                    def place(matrix):
                        return anchor+(p-anchor)@matrix
                    if kind in ('reuse','linear','fit_middle'):
                        q=branch(m,h,pre,commands,place(r))
                    else:
                        q=branch(m,h,pre,commands,p)
                    if kind=='terminal':
                        q=p[:,None]+(q-p[:,None])@r
                    measures[tag].setdefault(kind,[]).append(score(q,y,phys))
                    if kind=='reuse':
                        torch.testing.assert_close((place(r)-p).norm(dim=-1),(place(r.T)-p).norm(dim=-1),atol=5e-6,rtol=5e-5)
                        for name,reader in [('reverse',place(r.T)),('remove',p)]:
                            measures[tag].setdefault(name,[]).append(score(branch(m,h,pre,commands,reader),y,phys))
        out['seeds'][str(seed)]=row
    out['scores']={k:{ref:summarize(rows,ref)['reuse'] for ref in rows if ref!='reuse'} for k,rows in measures.items()}
    out['relative_mse_pct']={k:{name:100*(np.mean([v['mse'] for v in rows['reuse']])/np.mean([v['mse'] for v in arm])-1) for name,arm in rows.items()} for k,rows in measures.items()}
    (HERE/f'reuse-rotation-training-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['moments'],out['scores']['natural']['ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
