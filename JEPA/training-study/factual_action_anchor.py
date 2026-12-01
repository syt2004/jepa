"""Can one factual outcome locate a better state at which to compare actions?"""
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from forecast_rotation import training_data
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


def measure(model, panel, donors):
    ids, hist, pre, cmd, target, physical = panel
    n, k = cmd.shape[:2]
    d = target.shape[-1]
    mid = model.predict(hist[:, :2], model.action_encoder(pre))[:, -1]
    real = hist[:, 2]
    def read(x, action, index):
        raw = torch.cat((pre[index], action[:, None]), 1)
        return model.predict(torch.cat((hist[index, :2], x[:, None]), 1),
                             model.action_encoder(raw))[:, -1]

    def menu(x, ix):
        return read(x.repeat_interleave(k, 0), cmd[ix].flatten(0, 1),
                    ix.repeat_interleave(k)).reshape(len(ix), k, d)

    all_ix = torch.arange(n)
    native = menu(mid, all_ix)
    teacher = menu(real, all_ix)
    chord = (native - teacher).double()
    err = (native - target).double()
    den = chord.square().sum(-1, keepdim=True)
    alpha = ((err*chord).sum(-1, keepdim=True)/den.clamp_min(1e-20)).clamp(0, 1).to(mid)
    # On the affine chord this is the exact constrained minimizer.
    fitted = (err-alpha*chord).square().sum(-1)
    assert (fitted <= torch.minimum(err.square().sum(-1),(err-chord).square().sum(-1))+1e-9).all()
    guess = donors[torch.randint(len(donors),(n,),generator=torch.Generator().manual_seed(8429))]
    summaries = {}
    variants = ('ordinary', 'predicted', 'observed', 'fitted', 'wrong_start')
    for a in range(k):
        other = torch.arange(k)!=a
        x = mid.detach().requires_grad_()
        pa = read(x,cmd[:,a],all_ix)
        pb = read(x,guess,all_ix)
        grad = torch.autograd.grad(pa,x,pa.detach()-target[:,a])[0]
        for name in variants:
            if name=='ordinary':
                direction = grad
            else:
                w = {'predicted':torch.zeros_like(alpha[:,a]),'observed':torch.ones_like(alpha[:,a]),
                     'fitted':alpha[:,a],'wrong_start':alpha[:,a].roll(1,0)}[name]
                state = mid - w*(mid-real)
                at_state = menu(state, all_ix)
                offset = target[:,a]-at_state[:,a]
                surrogate = read(state,guess,all_ix) + offset
                gp = torch.autograd.grad(pb,x,pb.detach()-surrogate,retain_graph=True)[0]
                direction = .5*(grad+gp)
                transferred = at_state + offset[:,None]
                torch.testing.assert_close(transferred[:,a],target[:,a],atol=1e-6,rtol=1e-5)
                cf = (transferred[:,other].double()-target[:,other]).square().mean((1,2)).numpy()
            # Give every arm exactly the same intermediate state movement.
            size = .1*(mid-real).norm(dim=-1,keepdim=True)
            changed = menu(mid-size*normalize(direction,dim=-1), all_ix)[:,other].double()
            y = target[:,other]
            mse = (changed-y).square().mean((1,2)).numpy()
            cost = (changed[:,:,None]-y[:,None]).square().mean(-1).numpy()
            phys = pair_metrics(cost,physical[:,other][:,:,other])
            row = {'end':mse,'hits':np.array(phys['correct']),'trials':np.array(phys['trials'])}
            if name!='ordinary':
                row['cf']=cf
            stats = summaries.setdefault(name,{})
            for key,val in row.items():
                stats.setdefault(key,[]).append(val)
    avg = {mode:{key:np.mean(v,axis=0) for key,v in stats.items()} for mode,stats in summaries.items()}
    metrics = {}
    for ref in variants:
        if ref=='fitted':
            continue
        metrics[ref] = {key:ratios(100*(avg[ref][key]-avg['fitted'][key]),avg[ref][key])
                        for key in ('end','cf') if key in avg[ref]}
        metrics[ref]['physical_pp'] = ratios(100*(avg['fitted']['hits']-avg[ref]['hits']),avg[ref]['trials'])
    return {'ids':ids,'actions':k,'alpha_mean':float(alpha.mean()),'alpha_at_zero':float((alpha==0).float().mean()),
            'alpha_at_one':float((alpha==1).float().mean()),'vs':metrics,
            'per_start':{arm:{key:v.tolist() for key,v in row.items()} for arm,row in avg.items()}}


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        ids,_,raw = training_data(task,set())
        tests = test_sets(task,set(ids))
        model = model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
        out = {tag:measure(model,tests[tag],raw[:,2]) for tag in ('shared','natural')}
        (HERE / f'factual-action-anchor-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,{key:out['shared']['vs'][key] for key in ('ordinary','predicted')},flush=True)
