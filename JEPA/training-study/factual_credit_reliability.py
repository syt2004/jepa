"""Can an observed middle frame identify a factual update that also helps untouched actions?"""
import itertools
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from forecast_rotation import branch, training_data
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


def measure(m, panel, donors, radius=.1):
    ids, h, pre, cmd, y, physical = panel
    p = m.predict(h[:, :2], m.action_encoder(pre))[:, -1].detach()
    err = (p-h[:, 2]).double()
    n, k, _ = cmd.shape
    base = branch(m,h,pre,cmd,p).detach().double()
    gradients = []
    for j in range(k):
        mid = p.detach().requires_grad_()
        out = branch(m,h,pre,cmd[:,j:j+1],mid)[:,0]
        gradients.append(torch.autograd.grad(out,mid,2*(out-y[:,j])/out.shape[-1])[0].double())
    g = torch.stack(gradients,1)
    u = normalize(g,dim=-1)
    size = radius * err.norm(dim=1,keepdim=True)
    with torch.no_grad():
        ends = torch.stack([branch(m,h,pre,cmd,p-(size*vec).to(p)) for vec in u.unbind(1)],1).double()
    loss = (ends-y[:,None]).square().mean(-1)
    score = {'agreement': (u*normalize(err,dim=-1)[:,None]).sum(-1).numpy(),
             'wrong_start': (u*normalize(err.roll(1,0),dim=-1)[:,None]).sum(-1).numpy(),
             'magnitude': g.norm(dim=-1).numpy(), 'residual':(base-y).square().mean(-1).numpy()}
    # One independent logged action per start. No observed endpoint for it is supplied.
    # Both candidate updates at a start are judged by exactly the same probe.
    draw = torch.randint(len(donors),(n,),generator=torch.Generator().manual_seed(196951))
    alternative = donors[draw,None]
    mid = p.detach().requires_grad_()
    target = branch(m,h,pre,alternative,h[:,2]).detach()
    estimate = branch(m,h,pre,alternative,mid)
    axis = torch.autograd.grad(estimate,mid,estimate.detach()-target)[0].double()
    score['future_agreement'] = (u*normalize(axis,dim=-1)[:,None]).sum(-1).numpy()
    score['future_wrong_start'] = (u*normalize(axis.roll(1,0),dim=-1)[:,None]).sum(-1).numpy()
    counts = {m:{k:np.zeros(n) for k in ('loss','right','physical')} for m in (*score,'random','oracle','physical_oracle')}
    denom, physical_trials = np.zeros(n),np.zeros(n)
    pairs = list(itertools.combinations(range(k),2))
    for a,b in pairs:
        keep = [j for j in range(k) if j not in (a,b)]
        ref = (base[:,keep]-y[:,keep]).square().mean((1,2)).numpy()
        la, lb = [loss[:,j,keep].mean(1).numpy() for j in (a,b)]
        def correct(j):
            costs = (ends[:,j,keep,None]-y[:,None,keep]).square().mean(-1).numpy()
            return pair_metrics(costs, physical[:,keep][:,:,keep])
        ca,cb = correct(a),correct(b)
        assert ca['trials']==cb['trials']
        physical_trials += ca['trials']
        denom += ref
        better = np.sign(lb-la)
        best_physical = np.sign(np.array(ca['correct'])-np.array(cb['correct']))
        for name,row in counts.items():
            if name=='physical_oracle':
                pref = best_physical
            elif name=='oracle':
                pref = better
            elif name=='random':
                pref = 0
            else:
                pref = np.sign(score[name][:,a]-score[name][:,b])
            wa = (1+pref)/2
            row['loss'] += wa*la+(1-wa)*lb
            row['right'] += (1+pref*better)/2
            row['physical'] += wa*np.array(ca['correct'])+(1-wa)*np.array(cb['correct'])
    agg = lambda x,y: ratios(100*x,y)
    assert physical_trials.sum()>0
    report = {name:{'accuracy':agg(row['right'],np.full(n,len(pairs))),
                    'mse_vs_random':agg(counts['random']['loss']-row['loss'],denom),
                    'physical_vs_random_pp':agg(row['physical']-counts['random']['physical'],physical_trials),
                    'revealed_vs_arm_physical_pp':agg(counts['agreement']['physical']-row['physical'],physical_trials),
                    'future_vs_arm_physical_pp':agg(counts['future_agreement']['physical']-row['physical'],physical_trials),
                    'future_vs_arm_mse':agg(row['loss']-counts['future_agreement']['loss'],denom),
                    'revealed_vs_arm_mse':agg(row['loss']-counts['agreement']['loss'],denom)}
              for name,row in counts.items()}
    return {'ids':ids,'actions':k,'radius':radius,'fraction_of_pairs_tied':float(np.mean([
        score['agreement'][:,a]==score['agreement'][:,b] for a,b in pairs])), 'result':report}


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        panels=test_sets(task,set())
        model=model_for(task,panels['shared'][3].shape[-1]//5).eval().requires_grad_(False)
        train_ids,_,raw=training_data(task,set())
        assert all(set(train_ids).isdisjoint(v[0]) for v in panels.values())
        result={tag:measure(model,v,raw[:,2]) for tag,v in panels.items() if v[1].shape[1]>=3 and v[3].shape[1]>=6}
        result['shared_full_radius']=measure(model,panels['shared'],raw[:,2],radius=1.)
        (HERE/f'factual-credit-reliability-{task}.json').write_text(json.dumps(result,allow_nan=False))
        print(task,result['shared']['result']['agreement'],flush=True)
