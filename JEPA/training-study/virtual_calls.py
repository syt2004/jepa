"""Can one shared update reproduce the endpoint movement of two separately updated calls?"""
import json
import sys

import numpy as np
import torch

from action_interaction import shared
from action_moment import collect
from forecast_rotation import training_data
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from spatial_current import scoring


def augment(x):
    return torch.cat((x,torch.ones_like(x[:,:1])),dim=1)


def windows(z,u):
    h=z.unfold(1,4,1).transpose(2,3).reshape(-1,4,z.shape[-1])
    a=u.unfold(1,3,1).transpose(2,3).reshape(-1,3,u.shape[-1])
    return h,a


def setup(m,h,a):
    action=m.action_encoder(a)
    first=h[:,:2]
    f=augment(collect(m,first,action[:,:2]))
    def second(mid):
        context=torch.cat((first,mid.float()[:,None]),1)
        return augment(collect(m,context,action))
    return f,second


def pack(m,h,a,w,y=None):
    f,second=setup(m,h,a)
    p=(f@w.T).float().detach()
    if y is None:
        return f,second
    p.requires_grad_()
    g=second(p)
    q=g@w.T
    r=y.double()-q.detach()
    u,=torch.autograd.grad(q,p,r)
    du=u.double().T@f/len(f)
    dv=r.T@g.detach()/len(g)
    assert torch.isfinite(du).all() and torch.isfinite(dv).all()
    return du,dv


def predictor(m,h,a,w):
    f,second=setup(m,h,a)
    def forward(first,last):
        return second(f@(w+first).T)@(w+last).T
    return forward


def transfer_mix(a,b,residual):
    x=torch.stack((a.flatten(),b.flatten()),1)
    gram=x.T@x
    slopes=x.T@residual.flatten()
    unconstrained=torch.linalg.pinv(gram,hermitian=True,rtol=1e-10)@slopes
    choices=[torch.tensor(v,dtype=x.dtype) for v in ((1.,0.),(0.,1.),(.5,.5))]
    if (unconstrained>0).all():
        choices.append(unconstrained/unconstrained.sum())
    choices=torch.stack(choices)
    gain=(choices@slopes)/(choices*(choices@gram)).sum(1).clamp_min(1e-24).sqrt()
    return float(choices[gain.argmax(),0])


def calibration(call,want,read,old,y,all_gradient=None):
    # A small shared step is set using the logged rollout, prior to reading test outcomes.
    s=want+read
    d=want-read
    size=.05*(y-old).square().mean().sqrt()
    small=size/((call(s*1e-4,s*1e-4)-old)/1e-4).square().mean().sqrt().clamp_min(1e-20)
    s,d=s*small,d*small
    center=call(s,s)
    left,right=call(s+d,s),call(s-d,s)
    # Two scalar central differences, each made with the other call fixed.
    a=(left-right)/2
    b=(call(s,s+d)-call(s,s-d))/2
    denom=(a+b).square().sum().clamp_min(1e-24)
    alpha=((a.square().sum()-b.square().sum())/denom).clamp(-1,1)
    label_alpha=(((y-center)*(a+b)).sum()/denom).clamp(-1,1)
    virtual=call(s+d,s-d)
    oracle=((virtual-center)*(a+b)).sum()/denom
    native_rms=(center-old).square().mean().sqrt()
    arms={'ordinary':(s,s),'virtual':(s+d,s-d),'merged':(s+alpha*d,s+alpha*d),
          'opposite':(s-alpha*d,s-alpha*d),'writer':(s+d,s+d),'reader':(s-d,s-d),
          'validation':(s+label_alpha*d,s+label_alpha*d)}
    if all_gradient is not None:
        motion_u=call(s+d,s+d)-old
        motion_v=call(s-d,s-d)-old
        target_weight=transfer_mix(motion_u,motion_v,y-old)
        permuted=y.reshape(-1,3,y.shape[-1]).roll(1,0).reshape_as(y)
        wrong_weight=transfer_mix(motion_u,motion_v,permuted-old)
        transfer=s+(2*target_weight-1)*d
        wrong=s+(2*wrong_weight-1)*d
        arms={'ordinary':(s,s),'all_data':(all_gradient*small,all_gradient*small),
              'transfer':(transfer,transfer),'wrong':(wrong,wrong),'validation':arms['validation']}
    out={}
    realized={}
    for k,(one,two) in arms.items():
        # Same calibration-output RMS movement as ordinary; use an actual finite re-evaluation below.
        raw=(call(one,two)-old).square().mean().sqrt()
        factor=native_rms/raw.clamp_min(1e-24)
        if all_gradient is not None:
            actual=(call(one*factor,two*factor)-old).square().mean().sqrt()
            factor=factor*native_rms/actual.clamp_min(1e-24)
            realized[k]=float((call(one*factor,two*factor)-old).square().mean().sqrt()/native_rms)
        out[k]=(one,two,one*factor,two*factor)
    info=dict(alpha=float(alpha),oracle_alpha=float(oracle),label_alpha=float(label_alpha),scale=float(small),
                    achieved_relative_rms=float(native_rms/(y-old).square().mean().sqrt()),
                    writer_energy=float(a.square().sum()),reader_energy=float(b.square().sum()))
    if all_gradient is not None:
        info.update(weight=target_weight,wrong_weight=wrong_weight,relative_rms=realized)
    return out,info


def test_bank(m,bank,w):
    ids,h,prefix,actions,y,physical=bank
    n,k=y.shape[:2]
    h=h.repeat_interleave(k,0)
    a=torch.cat((prefix.repeat_interleave(k,0),actions.reshape(n*k,1,-1)),1)
    evaluate=predictor(m,h,a,w)
    return ids,y.double(),physical,lambda f,g:evaluate(f,g).reshape(n,k,-1)


def run(task,transfer=False):
    banks={'eight':shared(task),'twelve':native_bank(task)}
    excluded=set().union(*(set(b[0]) for b in banks.values()))
    ids,z,raw=training_data(task,excluded)
    m=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    w=torch.cat((head.weight,head.bias[:,None]),1).detach().double()
    all_gradient=None
    if transfer:
        h,a=windows(z,raw)
        all_gradient=sum(pack(m,h,a,w,h[:,3]))
    tests={k:test_bank(m,b,w) for k,b in banks.items()}
    out={'ids':{k:v[0] for k,v in tests.items()},'splits':[]}
    for seed in (1627,2999,4969,7481):
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,cal=order[:64],order[64:]
        h,a=windows(z[fit],raw[fit])
        u,v=pack(m,h,a,w,h[:,3])
        with torch.no_grad():
            h,a=windows(z[cal],raw[cal])
            call=predictor(m,h,a,w)
            old=call(0,0)
            arms,info=calibration(call,u,v,old,h[:,3].double(),all_gradient)
            row=dict(fit=ids[fit].tolist(),cal=ids[cal].tolist(),calibration=info,panels={})
            for tag,(_,y,physical,forward) in tests.items():
                native=forward(0,0)
                ideal=forward(*arms['virtual'][:2]) if not transfer else None
                gap=lambda q:(q-y).square().mean((1,2)).tolist()
                row['panels'][tag]=r={'base':gap(native)}
                for name,(aa,bb,scaled_a,scaled_b) in arms.items():
                    scaled=forward(scaled_a,scaled_b)
                    c=(scaled[:,:,None]-y[:,None]).square().mean(-1).numpy()
                    r[name]=dict(matched=gap(scaled),score=scoring(c,physical))
                    if ideal is not None:
                        q=forward(aa,bb)
                        r[name].update(error=gap(q),fidelity=(q-ideal).square().mean((1,2)).tolist())
            out['splits'].append(row)
    stem='virtual-calls-transfer' if transfer else 'virtual-calls'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--transfer' in sys.argv[2:])
