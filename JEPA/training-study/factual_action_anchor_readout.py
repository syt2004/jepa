"""Fit the deployed prediction head directly to alternative-action targets made from ordinary logs."""
import json
import sys

import torch
from torch.nn.functional import pad

from action_moment import collect
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids,z,u = training_data(task,set())
    val = native_bank(task)
    tests = test_sets(task,set(ids)|set(val[0]))
    panels = {'six':tests['natural'],'twelve':val}
    assert all(set(ids).isdisjoint(p[0]) for p in panels.values())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head = m.pred_proj.net[-1]
    original = {k:v.clone() for k,v in head.state_dict().items()}
    def feature(h,a):
        return pad(collect(m,h,m.action_encoder(a)),(0,1),value=1.)
    w = torch.cat((head.weight,head.bias[:,None]),1).double().T
    seeds = [523,1537,3929,6151,8191,12007]
    rows={tag:{} for tag in panels}
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        ix = torch.randperm(len(z),generator=g)[:80]
        perm = ix.roll(1)
        design,target={},{}
        for t in range(3):
            h,a = z[ix,t:t+2],u[ix,t:t+3]
            y1,y2 = z[ix,t+2],z[ix,t+3].double()
            v1 = feature(h,a[:,:2])
            mid = (v1@w).to(h)
            alt = torch.cat((a[:,:2],u[perm,t+2:t+3]),1)
            def pair(x):
                h3=torch.cat((h,x[:,None]),1)
                return feature(h3,a),feature(h3,alt)
            va,vb=pair(mid)
            pa,pb=va@w,vb@w
            ta,tb=pair(y1)
            chord = pa-ta@w
            wt = ((pa-y2)*chord).sum(1,keepdim=True)/chord.square().sum(1,keepdim=True).clamp_min(1e-20)
            wt=wt.clamp(0,1)
            # The reference only receives real transitions. All auxiliary arms add exactly
            # one extra action with the same feature matrix; only its target varies.
            for mode in ('ordinary','predicted','observed','fitted','wrong_start','constant'):
                x = [v1, va]
                r = [y1.double()-mid.double(),y2-pa]
                if mode!='ordinary':
                    if mode=='predicted':
                        da,db=va,vb
                    elif mode=='observed':
                        da,db=ta,tb
                    else:
                        frac={'fitted':wt,'wrong_start':wt.roll(1,0),'constant':wt.mean()}[mode]
                        da,db=pair(mid+frac.to(mid)*(y1-mid))
                    x.append(vb)
                    r.append(y2+(db-da)@w-pb)
                design.setdefault(mode,[]).extend(x)
                target.setdefault(mode,[]).extend(r)
        for mode in design:
            x,r=torch.cat(design[mode]),torch.cat(target[mode])
            gram=x.T@x
            scale=x.square().sum(-1).mean()
            delta=torch.linalg.solve(gram+scale*torch.eye(len(gram),dtype=gram.dtype),x.T@r)
            new=w+delta
            head.weight.copy_(new[:-1].T.to(head.weight))
            head.bias.copy_(new[-1].to(head.bias))
            for tag,(_,h,pre,cmd,y,dist) in panels.items():
                p=rollout(m,h,pre,cmd).double()
                e=p-y
                cost=(p[:,:,None]-y[:,None]).square().mean(-1)
                row=pair_metrics(cost.numpy(),dist)
                row.update(mse=e.square().mean((1,2)).tolist(),
                           contrast=(e-e.mean(1,keepdim=True)).square().mean((1,2)).tolist())
                rows[tag].setdefault(mode,[]).append(row)
        head.load_state_dict(original)
    out=dict(seeds=seeds,train_pool=ids.tolist(),test={tag:p[0] for tag,p in panels.items()},rows=rows)
    (HERE/f'factual-action-anchor-readout-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,'done',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
