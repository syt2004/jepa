"""Separate dropout's input-variance gradient from action-conditioned forecast credit."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, SEEDS, model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


def with_bias(x):
    return torch.cat((x, torch.ones_like(x[:,:1])), dim=1)


def read(model, h, encoded_actions, state):
    ctx = torch.cat((h, state[:,None]),1)
    tokens = model.predictor(ctx, encoded_actions)[:,-1]
    features = model.pred_proj.net[:-1](tokens)
    return model.pred_proj.net[-1](features), features.detach().double()


def credit(model, h, a, m, target, seed, stochastic=True):
    model.predictor.train(stochastic)
    torch.manual_seed(seed)
    x = m.detach().requires_grad_()
    p, features = read(model,h,a,x)
    e = p.detach()-target
    grad = lambda value, variable, output: torch.autograd.grad(value,variable,output,retain_graph=True)[0].detach().double()
    same = grad(p,x,e)
    if not stochastic:
        return same, same, ((features,e.double()),)
    other = m.detach().requires_grad_()
    q, features2 = read(model,h,a,other)
    f = q.detach()-target
    same = (same + grad(q,other,f))/2
    cross = (grad(p,x,f) + grad(q,other,e))/2
    # The removed part contains no observed endpoint target.
    delta = (p-q).detach()
    variance = (grad(p,x,delta)-grad(q,other,delta))/2
    torch.testing.assert_close(same-cross,variance,atol=3e-6,rtol=3e-4)
    return same,cross,((features,e.double()),(features2,f.double()))


@torch.no_grad()
def windows(model,z,u):
    h = torch.cat([z[:,t:t+2] for t in range(3)])
    a = model.action_encoder(torch.cat([u[:,t:t+3] for t in range(3)]))
    middle = torch.cat([z[:,t+2] for t in range(3)])
    end = torch.cat([z[:,t+3] for t in range(3)])
    model.eval()
    f = collect(model,h,a[:,:2])
    m = model.pred_proj.net[-1](f.float())
    return h,a,m,middle,end,with_bias(f)


def diagnostic(model,z,u):
    # Two nonoverlapping Monte Carlo averages distinguish systematic credit from estimator noise.
    h,a,p,zmid,y,_ = windows(model,z,u)
    out = {}
    for role,m in [('rolled',p),('observed',zmid)]:
        exact = credit(model,h,a,m,y,0,False)[0]
        batches = [credit(model,h,a,m,y,29113+31*i)[:2] for i in range(12)]
        s,c = [torch.stack(row) for row in zip(*batches)]
        b = s-c
        squared = lambda v:v.square().sum(-1)
        product = lambda a,b:(a*b).sum(-1)
        per = lambda v:v.reshape(3,len(z)).mean(0).numpy()
        den = per(squared(exact))
        independent_product = lambda v: product(v[:6].mean(0),v[6:].mean(0))
        sign_gain = independent_product(s-exact)-independent_product(c-exact)
        out[role] = {
            'variance_gradient_energy_pct':ratios(100*per(independent_product(b)),den),
            'systematic_squared_error_saved_pct':ratios(100*per(sign_gain),den),
            'two_draw_squared_error_saved_pct':ratios(100*per((squared(s-exact)-squared(c-exact)).mean(0)),den),
            'variance_alignment_with_eval_pct':ratios(100*per(product(b.mean(0),exact)),den),
        }
    model.eval()
    return out


def steps(model,z,u,seed):
    h,a,p,middle,y,first = windows(model,z,u)
    direct = (p-middle).double().T@first
    gradients = {k:direct.clone() for k in ('same','cross','deterministic','extra_variance')}
    for start in range(0,len(h),48):
        s = slice(start,start+48)
        plain,_,teacher = credit(model,h[s],a[s],p[s],y[s],0,False)
        same,cross,reads = credit(model,h[s],a[s],p[s],y[s],seed*19+start)
        direct_later = sum(e.T@with_bias(f) for f,e in reads)/len(reads)
        for k,g in [('same',same),('cross',cross),('extra_variance',2*same-cross)]:
            gradients[k] += direct_later + g.T@first[s]
        f,e = teacher[0]
        gradients['deterministic'] += e.T@with_bias(f) + plain.T@first[s]
    model.eval()
    g = gradients['same']
    # Set the ordinary schedule once; all methods use the same parameter step length.
    radius = .1*(p-middle).norm()*g.norm()/(first@g.T).norm()
    out = {k:-v*(radius/v.norm()) for k,v in gradients.items()}
    gap = gradients['same']-gradients['cross']
    return out,float(gap.norm()/g.norm())


@torch.no_grad()
def score(model,panel):
    _,h,a,options,y,physical = panel
    p = rollout(model,h,a,options).double()
    cost = (p[:,:,None]-y[:,None].double()).square().mean(-1)
    err = p-y.double()
    action_error = (err-err.mean(1,keepdim=True)).square().mean((1,2))
    return pair_metrics(cost.numpy(),physical),action_error.numpy()


def run(task):
    ids,z,u = training_data(task,set())
    panels = test_sets(task,set())
    panels['twelve'] = native_bank(task)
    assert set(panels['shared'][0]).isdisjoint(panels['twelve'][0])
    assert all(set(ids).isdisjoint(p[0]) for p in panels.values())
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    rates = sorted({layer.p for layer in model.predictor.modules() if isinstance(layer,torch.nn.Dropout)})
    assert .1 in rates
    choice = torch.randperm(len(ids),generator=torch.Generator().manual_seed(47561))[:32]
    out = {'dropout_rates':rates,'diagnostic_ids':ids[choice].tolist(),'diagnostic':diagnostic(model,z[choice],u[choice]),
           'training':[],'panels':{}}
    head = model.pred_proj.net[-1]
    w,b = head.weight.clone(),head.bias.clone()
    plans = {k:{} for k in panels}
    errors = {k:{} for k in panels}
    for seed in SEEDS:
        head.weight.copy_(w)
        head.bias.copy_(b)
        ix = torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))[:80]
        changes,fraction = steps(model,z[ix],u[ix],seed)
        out['training'].append({'ids':ids[ix].tolist(),'seed':seed,'relative_gradient_change':fraction})
        for k,step in {'native':torch.zeros_like(changes['same']),**changes}.items():
            head.weight.copy_(w+step[:,:-1].to(w))
            head.bias.copy_(b+step[:,-1].to(b))
            for name,panel in panels.items():
                scores,err = score(model,panel)
                plans[name].setdefault(k,[]).append(scores)
                errors[name].setdefault(k,[]).append(err)
    for k,rows in plans.items():
        means = {tag:np.mean(v,axis=0) for tag,v in errors[k].items()}
        out['panels'][k] = {'ids':panels[k][0],
            'physical':{ref:summarize(rows,ref)['cross'] for ref in rows},
            'action_error_saved_pct':{ref:ratios(100*(v-means['cross']),means['native']) for ref,v in means.items()}}
    (HERE/f'dropout-temporal-credit-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['diagnostic']['rolled'],out['panels']['twelve']['physical']['same'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
