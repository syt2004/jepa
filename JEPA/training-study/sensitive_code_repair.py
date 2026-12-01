"""Can the rest of a forecast reconstruct its eight most influential coordinates?"""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import branch,training_data
from method_pilot import HERE,SEEDS,model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from state_mean_readout import select
from trace_offset import test_sets
from witness_switch import pair_metrics


def sample_gradients(m,z,u):
    rows = []
    for j in range(3):
        ac = m.action_encoder(u[:,j:j+3])
        hist = z[:,j:j+2]
        mid = m.predict(hist,ac[:,:2])[:,-1].detach().requires_grad_()
        yp = m.predict(torch.cat((hist,mid[:,None]),1),ac)[:,-1]
        rng = torch.Generator().manual_seed(14911+j)
        probes = torch.randn((16,*yp.shape),generator=rng)
        rows.append(torch.stack([torch.autograd.grad(yp,mid,v,retain_graph=True)[0].detach().double() for v in probes],1))
    return torch.cat(rows,1)


def gain(direction,needed):
    return float((direction*needed).sum()/direction.square().sum().clamp_min(1e-20))


def run(task):
    ids,z,u = training_data(task,set())
    panels = test_sets(task,set())
    panels['twelve'] = native_bank(task)
    assert all(set(ids).isdisjoint(panel[0]) for panel in panels.values())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    gradients = sample_gradients(m,z,u)
    with torch.no_grad():
        pred = torch.stack([m.predict(z[:,j:j+2],m.action_encoder(u[:,j:j+2]))[:,-1] for j in range(3)],1).double()
        target = z[:,2:5].double()
        forecast = {k:m.predict(h[:,:2],m.action_encoder(pre))[:,-1].double() for k,(_,h,pre,_,_,_) in panels.items()}
        scores = {k:{} for k in panels}
        errors = {k:{} for k in panels}
        diagnostic = {k:{} for k in panels}
        calibration = []
        for seed in SEEDS:
            perm = torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
            fit,val,cal = perm[:64],perm[64:88],perm[88:]
            g = gradients[fit].flatten(0,1)
            q = torch.linalg.eigh(g.T@g)[1][:,-8:]
            random = torch.linalg.qr(torch.randn(q.shape,dtype=q.dtype,generator=torch.Generator().manual_seed(seed+981)))[0]
            settings = {}
            for name,basis in [('sensitive',q),('random',random)]:
                def parts(t):
                    b = t@basis
                    return t-b@basis.T,b
                xf,yf = parts(z[fit].flatten(0,1).double())
                xv,yv = parts(z[val].flatten(0,1).double())
                w,b = select(xf,yf,xv,yv)
                def delta(t):
                    vis,read = parts(t)
                    return vis@w+b-read
                beta = np.clip(gain(delta(pred[cal]),(target[cal]-pred[cal])@basis),0.,1.)
                settings[name] = float(beta)
                # Ordinary supervised correction constrained to the very same eight output directions.
                sw,sb = select(pred[fit].flatten(0,1),((target-pred)[fit]@basis).flatten(0,1),
                               pred[val].flatten(0,1),((target-pred)[val]@basis).flatten(0,1))
                for tag,(_,hist,pre,cmd,goals,phys) in panels.items():
                    p = forecast[tag]
                    candidates = {name:p+beta*delta(p)@basis.T}
                    if name=='sensitive':
                        candidates.update(native=p,supervised=p+(p@sw+sb)@basis.T,
                                          uncalibrated=p+delta(p)@basis.T)
                        if hist.shape[1]>=3:
                            truth = hist[:,2].double()
                            true_delta = (truth-p)@basis
                            candidates['oracle'] = p+true_delta@basis.T
                            clean = delta(truth)
                            propagated = parts(p-truth)[0]@w
                            torch.testing.assert_close(clean+propagated,delta(p)-true_delta)
                            # If the complement were exact, only the clean reconstruction defect would remain.
                            candidates['clean_complement'] = p+(true_delta+clean)@basis.T
                            stats = {'clean_err':clean.square().mean(-1),
                                'clean_base':(truth@basis-yf.mean(0)).square().mean(-1),
                                'forecast_err':(delta(p)-true_delta).square().mean(-1),
                                'propagated':propagated.square().mean(-1),
                                'cross_term':2*(clean*propagated).mean(-1),
                                'original_err':true_delta.square().mean(-1)}
                            for k,s in stats.items():
                                diagnostic[tag].setdefault(k,[]).append(s.numpy())
                    for k,choice in candidates.items():
                        ep = branch(m,hist,pre,cmd,choice.float()).double()
                        errors[tag].setdefault(k,[]).append((ep-goals).square().mean((1,2)).numpy())
                        costs = (ep[:,:,None]-goals[:,None].double()).square().mean(-1)
                        scores[tag].setdefault(k,[]).append(pair_metrics(costs.numpy(),phys))
            calibration.append(settings)
        out = {'strengths':calibration,'panels':{}}
        for tag,rows in scores.items():
            avg = {k:np.mean(v,0) for k,v in errors[tag].items()}
            row = {'ids':panels[tag][0],'physical':{k:summarize(rows,k)['sensitive'] for k in rows},
                   'each_vs_native':{k:ratios(100*(avg['native']-v),avg['native']) for k,v in avg.items()},
                   'vs_supervised':ratios(100*(avg['supervised']-avg['sensitive']),avg['native'])}
            if diagnostic[tag]:
                a = {k:np.mean(v,0) for k,v in diagnostic[tag].items()}
                row['actual_state_recovery_pct'] = ratios(100*(a['clean_base']-a['clean_err']),a['clean_base'])
                row['forecast_coordinate_error_saved_pct'] = ratios(100*(a['original_err']-a['forecast_err']),a['original_err'])
                np.testing.assert_allclose(a['forecast_err'],a['clean_err']+a['propagated']+a['cross_term'],rtol=1e-9,atol=1e-12)
                row['imputation_error_over_original'] = {k:ratios(a[k],a['original_err']) for k in ('clean_err','propagated','cross_term','forecast_err')}
            out['panels'][tag] = row
    (HERE/f'sensitive-code-repair-{task}.json').write_text(json.dumps(out,allow_nan=False))
    row = out['panels']['shared']
    print(task,calibration,row['actual_state_recovery_pct'],row['each_vs_native']['sensitive'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
