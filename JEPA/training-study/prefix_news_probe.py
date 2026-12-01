"""Test whether a past observation predicts a subsequent forecast revision."""
import json
import sys
import numpy as np
import torch
from action_plane_summary import summarize
from forecast_rotation import branch,training_data
from method_pilot import HERE,model_for,SEEDS
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def forecasts(m,h,pre,cmd,real=None):
    ac=m.action_encoder(pre)
    prior=m.predict(h[:,:1],ac[:,:1])[:,-1:]
    poor=torch.cat((h[:,:1],prior),1)
    rich=h[:,:2]
    a=m.predict(poor,ac)[:,-1]
    b=m.predict(rich,ac)[:,-1]
    q=branch(m,poor,pre,cmd,a)
    p=branch(m,rich,pre,cmd,b)
    if real is None:
        return q.double(),p.double()
    t=branch(m,rich,pre,cmd,real)
    curve=[branch(m,rich,pre,cmd,b+f*(real-b)).double() for f in (.25,.5)]
    return q.double(),p.double(),t.double(),curve


def ratios(numer,denom):
    numer=np.asarray(numer,dtype=float)
    denom=np.asarray(denom,dtype=float)
    n=len(numer)
    w=np.random.default_rng(1972).multinomial(n,np.full(n,1/n),6000)
    ci=np.quantile((w@numer)/(w@denom),[.025,.975])
    return [float(numer.sum()/denom.sum()),*ci.tolist()]


def inn(a,b):
    return (a*b).mean(-1)


def assess(panel,predictions,betas):
    ids,h,pre,cmd,y,physical=panel
    q,p,t,curve=predictions
    d=p-q
    den=inn(d,d)
    st=lambda v:v.mean(1).numpy()
    yc=y.double()
    base=inn(p-yc,p-yc)
    cost=lambda z:(z[:,:,None]-yc[:,None]).square().mean(-1).numpy()
    # These are physical choices among other actions, not endpoint retrieval.
    scores={'ordinary':[pair_metrics(cost(p),physical)],'true_middle':[pair_metrics(cost(t),physical)]}
    losses={}
    for tag,coefs in betas.items():
        sq=[]
        for beta in coefs:
            val=p+beta*d
            sq.append(st(inn(val-yc,val-yc)))
            if tag in ('teacher','endpoint','reverse','shuffle'):
                scores.setdefault(tag,[]).append(pair_metrics(cost(val),physical))
        losses[tag]=np.mean(sq,0)
    fixed=st(base)
    e0=base
    result={}
    v=t-p
    signal=st(inn(v,v))
    cross=2*st(inn(yc-t,v))
    torch.testing.assert_close(torch.from_numpy(signal+cross),torch.from_numpy(st(base-inn(yc-t,yc-t))))
    for label,state in zip(('quarter','half','true'),[*curve,t]):
        err=inn(state-yc,state-yc)
        diff=e0-err
        result[label]={'relative_gain_pct':ratios(100*st(diff),fixed),
                       'better_action_pct':float(100*(diff>0).double().mean()),
                       'strict_majority_starts':int(((diff>0).sum(1)>diff.shape[1]/2).sum())}
    return {'ids':ids,'radial':result,'replacement_terms':{
                'response_energy_pct':ratios(100*signal,fixed),'residual_alignment_pct':ratios(100*cross,fixed),
                'optimal_response_scale':ratios(st(inn(yc-p,v)),signal)},
            'slopes':{
                key:ratios(st(inn(v,d)),st(den)) for key,v in [('revision',t-p),('endpoint',yc-p),('teacher_error',yc-t)]},
            'mse':{k:ratios(100*(fixed-v),fixed) for k,v in losses.items()},
            'teacher_vs_endpoint':ratios(100*(losses['endpoint']-losses['teacher']),fixed),
            'rank':{ref:summarize(scores,ref) for ref in ('ordinary','endpoint','shuffle')}}


def coefficients(packs,groups):
    d,rev,err=packs
    out={k:[] for k in ('teacher','endpoint','reverse','shuffle')}
    for ix in groups:
        x=d[ix]
        denom=inn(x,x).sum()
        for k,v in [('teacher',rev[ix]),('endpoint',err[ix]),('reverse',-rev[ix]),('shuffle',rev[ix].roll(1,0))]:
            out[k].append(float(inn(x,v).sum()/denom))
    return out


def run(task):
    tests=test_sets(task,set())
    ids,z,u=training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in tests.values())
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    windows=[forecasts(m,z[:,i:i+2],u[:,i:i+2],u[:,i+2:i+3],z[:,i+2])[:3] for i in range(3)]
    q,p,t=[torch.cat([row[j] for row in windows],1) for j in range(3)]
    packs=(p-q,t-p,z[:,3:].double()-p)
    groups=[torch.randperm(len(ids),generator=torch.Generator().manual_seed(s))[:80] for s in SEEDS]
    beta=coefficients(packs,groups)
    out={'train_ids':ids.tolist(),'fit':[[int(ids[i]) for i in ix] for ix in groups],'beta':beta,'panels':{}}
    for tag,panel in tests.items():
        _,h,pre,cmd,y,phys=panel
        preds=forecasts(m,h,pre,cmd,h[:,2])
        out['panels'][tag]=assess(panel,preds,beta)
    path=HERE/f'prefix-news-probe-{task}.json'
    path.write_text(json.dumps(out,allow_nan=False))
    v=out['panels']['shared']
    print(task,beta['teacher'],v['radial']['true'],v['slopes'],v['mse']['teacher'],v['rank']['ordinary']['teacher'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
