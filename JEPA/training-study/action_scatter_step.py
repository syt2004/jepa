"""Counterfactual one-step changes in action scatter at three stages of actual pixel training."""
import copy
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from channel_reference import prepare
from dropout_credit_pixels import setup
from method_pilot import HERE,SEEDS
from protected_pixels import images,resize,SIGReg
from target_shortening import routed_loss
from witness_switch import pair_metrics


@torch.no_grad()
def measure(model,bank):
    h,pre,options,goals,phys = bank
    model.eval()
    def encoded(x):
        z = torch.cat([model.encode({'pixels':images(part[:,None])})['emb'][:,0] for part in x.flatten(0,1).split(48)])
        return z.reshape(*x.shape[:2],-1)
    hist,y = encoded(h),encoded(goals)
    mid = model.predict(hist,model.action_encoder(pre))[:,-1:]
    n,k,d = y.shape
    ctx = torch.cat((hist,mid),1).repeat_interleave(k,0)
    act = torch.cat((pre.repeat_interleave(k,0), options.repeat(n,1)[:,None]),1)
    yp = model.predict(ctx,model.action_encoder(act))[:,-1].reshape_as(y)
    dist = (yp.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
    y = y.double()
    # Start means suffice to recompute *total* variance for each bootstrap resample.
    means = y.mean(1)
    within = (y-means[:,None]).square().mean((1,2))
    return (within.numpy(),means.numpy()),pair_metrics(dist.numpy(),phys.numpy())


def make_loss(model,x,u,ix,t,seed,j,reg,mode):
    model.train()
    torch.manual_seed(50177*seed+j)
    data = model.encode({'pixels':images(x[ix[:,None],t]),'action':u[ix[:,None],t[:,:3]]})
    z = data['emb']
    a,b = z[:,:3],z[:,1:]
    p = model.predict(a,data['act_emb'])
    main = (p-b.detach()).square().mean() if mode=='stop' else routed_loss(p,a,b,mode)
    torch.manual_seed(seed*139+j)
    return main+.09*reg(z.transpose(0,1))


def update(model,opt,loss):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()


def fractions(rows,weights):
    values,raw = [],[]
    for within,means in rows:
        w = weights@within
        count = weights.sum(1)
        w = w/count
        center = weights@means/count[:,None]
        between = weights@np.mean(means**2,1)/count-np.mean(center**2,1)
        values.append(w/(w+between))
        raw.append(w)
    return np.mean(values,0),np.mean(raw,0)


def run(task):
    px,u,ids,test,bank = prepare(task)
    x = resize(px[:64])
    del px
    levels = (0,24,72)
    scatter = {j:{} for j in levels}
    rank = {j:{} for j in levels}
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = setup(u.shape[-1])
        opt = torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
        rng = torch.Generator().manual_seed(seed+791)
        reg = SIGReg(num_proj=128)
        for j in range(73):
            ix = torch.randperm(64,generator=rng)[:12]
            t = torch.randint(3,(12,1),generator=rng)+torch.arange(4)
            if j in levels:
                init,optimizer = copy.deepcopy(m.state_dict()),copy.deepcopy(opt.state_dict())
                for mode in ('stop','protected','shuffled','ordinary'):
                    m.load_state_dict(init)
                    opt.load_state_dict(copy.deepcopy(optimizer))
                    loss = make_loss(m,x,u,ix,t,seed,j,reg,mode)
                    if mode=='stop':
                        # The running moments match the one forward call received by every arm.
                        a,b = measure(m,bank)
                        scatter[j].setdefault('before',[]).append(a)
                        rank[j].setdefault('before',[]).append(b)
                    update(m,opt,loss)
                    a,b = measure(m,bank)
                    scatter[j].setdefault(mode,[]).append(a)
                    rank[j].setdefault(mode,[]).append(b)
                # Ordinary is last and continues along the untouched reference training trajectory.
            else:
                update(m,opt,make_loss(m,x,u,ix,t,seed,j,reg,'ordinary'))
    n = len(test)
    bootstrap = np.random.default_rng(7014).multinomial(n,np.ones(n)/n,6000)
    weights = np.vstack([np.ones(n),bootstrap])
    out = {'test_ids':test.tolist(),'stages':{}}
    for j in levels:
        stats = {k:fractions(v,weights) for k,v in scatter[j].items()}
        record = {'base_action_share_pct':100*float(stats['before'][0][0]),'changes':{},'routed_physical':{}}
        for name,ref in [('ordinary','before'),('stop','before'),('ordinary','stop'),
                         ('protected','ordinary'),('protected','shuffled')]:
            vals = []
            for i in (0,1):
                diff = 100*(stats[name][i]/stats[ref][i]-1)
                vals.append([float(diff[0]),*np.quantile(diff[1:],[.025,.975]).tolist()])
            record['changes'][name+'_over_'+ref] = {'share_pct':vals[0],'raw_scatter_pct':vals[1]}
        record['routed_physical'] = {k:summarize(rank[j],k)['protected'] for k in rank[j]}
        out['stages'][j] = record
    (HERE/f'action-scatter-step-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,[out['stages'][j]['changes']['ordinary_over_stop']['share_pct'][0] for j in levels],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
