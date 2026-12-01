"""Can the missing action-difference update improve held-out physical branches?"""
import json
import sys

import torch

from action_moment import collect
from action_residual_reliability import calibrate,logged
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids,logs,raw=training_data(task,set())
    extra=native_bank(task)
    panel=test_sets(task,set(ids)|set(extra[0]))['shared']
    bank_ids,h,pre,commands,y,physical=panel
    n,k=commands.shape[:2]
    m=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    _,wit,_=calibrate(*logged(m,logs,raw))
    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    hist=h[:,:2].repeat_interleave(k,0)
    ac=m.action_encoder(torch.cat((pre.repeat_interleave(k,0),commands.flatten(0,1)[:,None]),1))
    def features(state):
        ctx=torch.cat((hist,state.repeat_interleave(k,0)[:,None]),1)
        return collect(m,ctx,ac).reshape(n,k,-1)
    head=m.pred_proj.net[-1]
    original=head.weight.clone()
    f=features(h[:,2])
    observed=f@original.double().T+head.bias.double()
    imagined=features(mid)@original.double().T+head.bias.double()
    err=observed-y
    d=imagined-observed
    alpha=(((imagined-y)*d).sum(-1)/d.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
    centered=f-f.mean(1,keepdim=True)
    past=wit[0]+wit[1]*(mid-h[:,2]).double()
    seeds=(523,1537,3929,6151,8191,12007)
    rows={arm:[] for arm in ('zero','oracle','factual','centered','fitted')}
    for seed in seeds:
        rng=torch.Generator().manual_seed(seed)
        order=torch.randperm(n,generator=rng)
        fit,test=order[:32],order[32:]
        a=torch.randint(k,(n,),generator=rng)
        index=torch.arange(n)
        selected=mid+alpha[index,a,None].to(h)*(h[:,2]-mid)
        s=features(selected)@original.double().T+head.bias.double()
        pseudo=observed-(y[index,a,None]+s-s[index,a,None])
        x=centered[fit].flatten(0,1)
        gram=x@x.T
        ridge=x.square().sum(-1).mean()
        def solve(residual):
            return x.T@torch.linalg.solve(gram+ridge*torch.eye(len(x),dtype=x.dtype),residual.flatten(0,1))
        def one(residual):
            v=torch.zeros_like(err)
            v[index,a]=k*residual
            return v
        actual=err[index,a]
        signals={'zero':torch.zeros_like(err),'oracle':err,'factual':one(actual),
                 'centered':one(actual-past),'fitted':pseudo}
        for arm,signal in signals.items():
            delta=solve(signal[fit])
            head.weight.copy_(original-delta.T.to(original))
            record={'train_ids':[bank_ids[i] for i in fit],'test_ids':[bank_ids[i] for i in test]}
            response=centered[test]@delta
            residual=err[test]-err[test].mean(1,keepdim=True)
            linear=(response*residual).sum((1,2))
            quadratic=response.square().sum((1,2))
            loo=((linear.sum()-linear)/(quadratic.sum()-quadratic).clamp_min(1e-20)).clamp(0,1)
            val_scale=(linear.sum()/quadratic.sum().clamp_min(1e-20)).clamp(0,1)
            record['calibration']={'scale_for_twelve':float(val_scale),'slope':float(linear.sum()),
                                   'loo_contrast':(residual-loo[:,None,None]*response).square().mean((1,2)).tolist()}
            for tag,pp,yy,phys in [('eight',observed[test]-f[test]@delta,y[test],physical[test]),
                                   ('twelve',rollout(m,*extra[1:4]).double(),extra[4],extra[5])]:
                e=pp-yy
                cost=(pp[:,:,None]-yy[:,None]).square().mean(-1)
                v=pair_metrics(cost.numpy(),phys)
                v.update(mse=e.square().mean((1,2)).tolist(),
                         contrast=(e-e.mean(1,keepdim=True)).square().mean((1,2)).tolist())
                record[tag]=v
            head.weight.copy_(original-(val_scale*delta.T).to(original))
            fixed=rollout(m,*extra[1:4]).double()
            residual=fixed-extra[4]
            cost=(fixed[:,:,None]-extra[4][:,None]).square().mean(-1)
            v=pair_metrics(cost.numpy(),extra[5])
            v.update(mse=residual.square().mean((1,2)).tolist(),
                     contrast=(residual-residual.mean(1,keepdim=True)).square().mean((1,2)).tolist())
            record['twelve_calibrated']=v
            rows[arm].append(record)
            head.weight.copy_(original)
    out={'seeds':seeds,'extra_ids':extra[0],'rows':rows}
    (HERE/f'action-contrast-oracle-step-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,'done',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
