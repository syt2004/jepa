"""Short matched training of the original predictor head on ordinary logged windows."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, model_for
from native_twelve_geometry import native_bank
from trace_offset import test_sets
from witness_switch import pair_metrics


def objective(model, z, u, mode):
    a = model.action_encoder(u)
    one = model.predict(z[:,:3],a)
    mid = one[:,1]
    h = z[:,:2]
    def read(x, actions):
        return model.predict(torch.cat((h,x[:,None]),1),actions)[:,-1]
    end = read(mid,a)
    loss = (one-z[:,1:]).square().mean()+(end-z[:,3]).square().mean()
    # All arms compute the same forwards and VJPs. Only the middle-state credit is replaced.
    alt = torch.cat((a[:,:2],a[:,2:].roll(1,0)),1)
    with torch.no_grad():
        chord = end-read(z[:,2],a)
        alpha = ((chord*(end-z[:,3])).sum(-1,keepdim=True)/
                 chord.square().sum(-1,keepdim=True).clamp_min(1e-15)).clamp(0,1)
        w = {'ordinary':alpha,'fitted':alpha,'wrong_start':alpha.roll(1,0),
             'predicted':torch.zeros_like(alpha),'observed':torch.ones_like(alpha)}[mode]
        state = mid-w*(mid-z[:,2])
        label = z[:,3]+read(state,alt)-read(state,a)
    x = mid.detach().requires_grad_()
    p,q = read(x,a),read(x,alt)
    g = torch.autograd.grad(p,x,2*(p.detach()-z[:,3])/p.shape[-1])[0]
    proxy = torch.autograd.grad(q,x,2*(q.detach()-label)/q.shape[-1])[0]
    if mode!='ordinary':
        loss = loss + .5*(mid*(proxy-g).detach()).sum(-1).mean()
    return loss


def run(task):
    ids,z,u = training_data(task,set())
    native = native_bank(task)
    panels = {'six':test_sets(task,set(ids)|set(native[0]))['natural'],'twelve':native}
    assert all(set(ids).isdisjoint(v[0]) for v in panels.values())
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    init = {k:v.clone() for k,v in head.state_dict().items()}
    head.requires_grad_(True)
    rows = {tag:{} for tag in panels}
    seeds = [523,1537,3929,6151,8191,12007]
    for seed in seeds:
        rng = torch.Generator().manual_seed(seed)
        batches = [(torch.randperm(len(z),generator=rng)[:16],
                    torch.randint(3,(16,1),generator=rng)+torch.arange(4)) for _ in range(16)]
        for mode in ('ordinary','fitted','observed','predicted','wrong_start'):
            head.load_state_dict(init)
            opt = torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix,t in batches:
                loss = objective(model,z[ix[:,None],t],u[ix[:,None],t[:,:3]],mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                for tag,(_,h,pre,cmd,y,dist) in panels.items():
                    pred = rollout(model,h,pre,cmd).double()
                    cost = (pred[:,:,None]-y[:,None]).square().mean(-1)
                    ans = pair_metrics(cost.numpy(),dist)
                    ans['mse'] = (pred-y).square().mean((1,2)).tolist()
                    rows[tag].setdefault(mode,[]).append(ans)
    out = {'train':ids.tolist(),'test':{tag:p[0] for tag,p in panels.items()},'seeds':seeds,'rows':rows}
    (HERE/f'factual-action-anchor-train-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task, {tag:np.mean([v['mse'] for v in arms['ordinary']])/np.mean([v['mse'] for v in arms['fitted']])-1
                 for tag,arms in rows.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
