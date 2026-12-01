"""Audit which part of the true action-contrast gradient survives pseudo-labelling."""
import json
import sys

import torch
from torch.nn.functional import pad

from action_moment import collect
from action_residual_reliability import calibrate,logged
from forecast_rotation import training_data
from method_pilot import HERE,model_for
from trace_offset import test_sets


@torch.no_grad()
def measure(model,bank,coef,witness,rolled=False):
    ids,h,pre,cmd,y,_=bank
    n,k=cmd.shape[:2]
    mid=model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
    hi=h[:,:2].repeat_interleave(k,0)
    ac=model.action_encoder(torch.cat((pre.repeat_interleave(k,0),cmd.flatten(0,1)[:,None]),1))
    def feat(s):
        ctx=torch.cat((hi,s.repeat_interleave(k,0)[:,None]),1)
        return pad(collect(model,ctx,ac),(0,1),value=1.).reshape(n,k,-1)
    real_feat,mid_feat=feat(h[:,2]),feat(mid)
    features=mid_feat if rolled else real_feat
    head=model.pred_proj.net[-1]
    W=torch.cat((head.weight,head.bias[:,None]),1).double().T
    z,p=real_feat@W,mid_feat@W
    student=features@W
    r=student-y
    past=(mid-h[:,2]).double()
    witness_value=(witness[0]+witness[1]*past)[:,None]
    ch=p-z
    w=(((p-y)*ch).sum(-1)/ch.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
    target=(features-features.mean(1,keepdim=True)).transpose(1,2) @ (r-r.mean(1,keepdim=True))/k
    # Exact head direction at the finite menu (omitting the shared MSE scale). Work in
    # feature space until the final multiplication to keep memory small.
    accum={}
    signed={}
    per_pair={}
    for a in range(k):
        selected=feat(mid+w[:,a,None].to(mid)*(h[:,2]-mid))@W
        feature_diff=features[:,a:a+1]-features
        actual=r[:,a:a+1]-r
        factual=r[:,a:a+1].expand_as(r)
        student_gap=student[:,a:a+1]-student
        anchor=student_gap-(selected[:,a:a+1]-selected)
        valid=(torch.arange(k)!=a).double()[None,:,None]
        arms={'true':actual,'factual':2*factual,'fitted':anchor,'observed':student_gap-(z[:,a:a+1]-z),
              'predicted':student_gap-(p[:,a:a+1]-p),
              'shrunken':(1-coef)*factual,'past_centered':2*(factual-witness_value)}
        for arm,res in arms.items():
            # Average over both orientations. For one revealed endpoint, 2*r_a
            # gives the exact target in expectation given an unordered pair.
            pair_sum=feature_diff.transpose(1,2)@(res*valid)/(2*k*k)
            accum[arm]=accum.get(arm,0)+pair_sum
            sq=feature_diff.square().sum(-1)
            signed[arm]=signed.get(arm,0)+(sq*(res*actual).sum(-1)).sum(1)
            per_pair[arm]=per_pair.get(arm,0)+(sq*(res-actual).square().sum(-1)).sum(1)
    for arm in ('true','factual','past_centered'):
        torch.testing.assert_close(accum[arm],target,atol=1e-10,rtol=1e-8)
    norm=target.square().sum((1,2))
    exact_error=per_pair['factual']
    return {'ids':ids,'actions':k,'scale':coef,
            'signal':{arm:{'mean_gradient_projection_pct':100*float((v*target).sum()/norm.sum()),
                           'mean_gradient_relative_error_pct':100*float((v-target).square().sum()/norm.sum()),
                           'pair_alignment_fraction':float(signed[arm].sum()/signed['true'].sum()),
                           'pair_error_gain_vs_factual_pct':100*float(1-per_pair[arm].sum()/exact_error.sum())}
                      for arm,v in accum.items()}}


if __name__=='__main__':
    torch.set_num_threads(2)
    rolled='--rolled' in sys.argv
    for task in (v for v in sys.argv[1:] if not v.startswith('--')):
        ids,z,u=training_data(task,set())
        panels=test_sets(task,set(ids))
        model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
        scale,witness,_=calibrate(*logged(model,z,u))
        out={tag:measure(model,panels[tag],scale,witness,rolled) for tag in ('shared','natural')}
        stem='action-anchor-contrast-rollout' if rolled else 'action-anchor-contrast-signal'
        (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,{a:round(v['mean_gradient_projection_pct'],2) for a,v in out['shared']['signal'].items()},flush=True)
