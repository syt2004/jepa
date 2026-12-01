"""Transport one factual terminal residual through two action-specific backward maps."""
import json
import sys
import numpy as np
import torch

from action_gradient_variate import center, reduction
from action_plane_summary import summarize
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, SEEDS, model_for
from native_twelve_geometry import native_bank
from trace_offset import test_sets
from witness_switch import pair_metrics


def guaranteed(first, second):
    """Minimum-norm point between the two action-indexed pullbacks."""
    delta=second-first
    alpha=(-(first*delta).sum(-1,keepdim=True)/delta.square().sum(-1,keepdim=True).clamp_min(1e-30)).clamp(0,1)
    return first+alpha*delta


def pullbacks(model,h,pre,m,real,cmd,y,all_sources,raw_labels=False,common_residual=False):
    n,k = cmd.shape[:2]
    def expand(v):
        return v.repeat_interleave(k,0)
    raw = torch.cat((expand(pre),cmd.flatten(0,1)[:,None]),1)
    ac = model.action_encoder(raw).detach()
    def read(z):
        return model.predict(torch.cat((expand(h),z[:,None]),1),ac)[:,-1].reshape(n,k,-1)
    x = expand(m.detach()).requires_grad_()
    p = read(x)
    with torch.no_grad():
        t = p.detach() if common_residual else read(expand(real))
    errors = t[:,:y.shape[1]]-y
    def pull(signal,retain):
        grad = torch.autograd.grad(p,x,signal.detach()*(2/p.shape[-1]),retain_graph=retain)[0]
        return grad.reshape(n,k,-1)
    if all_sources:
        g = pull(p-y,True)
        cross = torch.stack([pull(p-t+e[:,None],raw_labels or i+1<k) for i,e in enumerate(errors.unbind(1))],1)
        torch.testing.assert_close(cross.diagonal(dim1=1,dim2=2).transpose(1,2),g,rtol=2e-4,atol=1e-7)
        if raw_labels:
            plain = torch.stack([pull(p-label[:,None],i+1<k) for i,label in enumerate(y.unbind(1))],1)
            return g.double(),cross.double(),plain.double()
        return g.double(),cross.double()
    return pull(p-t+errors,False)


def diagnose(m,panel):
    ids,h,pre,cmd,y,_ = panel
    arrays = []
    for start in range(0,len(h),12):
        ix = slice(start,start+12)
        with torch.no_grad():
            mid = m.predict(h[ix,:2],m.action_encoder(pre[ix]))[:,-1]
        g,c = pullbacks(m,h[ix,:2],pre[ix],mid,h[ix,2],cmd[ix],y[ix],True)
        goal = g.mean(1,keepdim=True)
        def energy(v):
            return v.square().sum(-1).flatten(1).mean(1).numpy()
        arrays.append(np.stack([energy(center(g)),energy(.5*(g[:,:,None]+c)-goal[:,None]),
                                energy(c.mean(2)-goal),energy(c.mean((1,2))[:,None]-goal)]))
    base,one,all_,bias = np.concatenate(arrays,axis=1)
    return {'starts':len(ids),'n':cmd.shape[1],'one_alternative':reduction(base,one),
            'whole_menu':reduction(base,all_),'bias_sq_fraction_pct':100*bias.sum()/base.sum()}


def controls(m,panel):
    _,h,pre,cmd,y,_ = panel
    errors = []
    for start in range(0,len(h),12):
        ix = slice(start,start+12)
        with torch.no_grad():
            mid = m.predict(h[ix,:2],m.action_encoder(pre[ix]))[:,-1]
        g,c,plain = pullbacks(m,h[ix,:2],pre[ix],mid,h[ix,2],cmd[ix],y[ix],True,True)
        target = g.mean(1)[:,None,None]
        full = .5*(g[:,:,None]+c)
        naive = .5*(g[:,:,None]+plain)
        norm = full.norm(dim=-1,keepdim=True)
        length = torch.nn.functional.normalize(g,dim=-1)[:,:,None]*norm
        # Best possible scalar for each factual action sees the actual mean gradient.
        r = (g*target[:,0]).sum(-1,keepdim=True)/g.square().sum(-1,keepdim=True).clamp_min(1e-30)
        oracle = (r*g)[:,:,None]
        variants = [g[:,:,None],full,naive,length,oracle]
        errors.append(np.stack([(v-target).square().sum(-1).flatten(1).mean(1).numpy() for v in variants]))
    base,full,naive,length,oracle = np.concatenate(errors,axis=1)
    return {k:reduction(v,full) for k,v in [('ordinary',base),('copy_label',naive),('norm_only',length),('oracle_rescale',oracle)]}


def run(task,robust=False):
    native = native_bank(task)
    tests = test_sets(task,set(native[0]))
    ids,z,u = training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in [native,*tests.values()])
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    out = {} if robust else {'mechanism':{name:diagnose(m,p) for name,p in tests.items()}}
    path = HERE/(f'guaranteed-credit-{task}.json' if robust else f'shared-terminal-credit-{task}.json')
    head = m.pred_proj.net[-1]
    init = {k:v.detach().clone() for k,v in head.state_dict().items()}
    panels = {'six':tests['natural'],'twelve':native}
    rows = {tag:{} for tag in panels}
    for seed in SEEDS:
        for mode in (('ordinary','average','guaranteed') if robust else ('ordinary','transport','permuted')):
            gen = torch.Generator().manual_seed(seed)
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt = torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for step in range(16):
                ix = torch.randperm(len(z),generator=gen)[:16]
                t = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                x,raw = z[ix[:,None],t],u[ix[:,None],t[:,:3]]
                a = m.action_encoder(raw)
                pred = m.predict(x[:,:3],a)
                mid = pred[:,1]
                end = m.predict(torch.cat((x[:,:2],mid[:,None]),1),a)[:,-1]
                loss = (pred-x[:,1:]).square().mean()+(end-x[:,3]).square().mean()
                cmds = torch.stack((raw[:,2],raw[:,2].roll(1,0)),1)
                vec = pullbacks(m,x[:,:2],raw[:,:2],mid,x[:,2],cmds,x[:,3:4],False,common_residual=robust)
                if mode=='guaranteed':
                    delta = guaranteed(vec[:,0],vec[:,1])-vec[:,0]
                else:
                    delta = .5*(vec[:,1]-vec[:,0])
                if mode=='permuted':
                    delta = delta.roll(1,0)
                if mode!='ordinary':
                    loss = loss+(mid*delta.detach()).sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
            with torch.no_grad():
                for tag,(_,h,pre,cmd,y,d) in panels.items():
                    p = rollout(m,h,pre,cmd)
                    cost = (p.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
                    rows[tag].setdefault(mode,[]).append(pair_metrics(cost.numpy(),d))
    refs=('ordinary','average') if robust else ('ordinary','permuted')
    out['physical'] = {tag:{ref:summarize(v,ref) for ref in refs} for tag,v in rows.items()}
    out['train_ids'] = ids.tolist()
    out['test_ids'] = {tag:p[0] for tag,p in panels.items()}
    out['seeds'] = list(SEEDS)
    path.write_text(json.dumps(out,allow_nan=False))
    print(task,out['physical']['twelve']['ordinary']['guaranteed' if robust else 'transport'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in (s for s in sys.argv[1:] if not s.startswith('--')):
        if '--controls' in sys.argv:
            tests=test_sets(name,set())
            m=model_for(name,tests['shared'][3].shape[-1]//5).eval().requires_grad_(False)
            out={tag:controls(m,panel) for tag,panel in tests.items()}
            (HERE/f'terminal-credit-controls-{name}.json').write_text(json.dumps(out,allow_nan=False))
        else:
            run(name,'--robust' in sys.argv)
