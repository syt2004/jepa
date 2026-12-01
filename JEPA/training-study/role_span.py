"""How much endpoint correction is reachable if the same two writes can act at different times?"""
import json
import sys

import torch

from action_interaction import shared
from forecast_rotation import training_data
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from spatial_current import scoring
from virtual_calls import pack,predictor,setup,test_bank,windows


def motions(call,u,v):
    original=call(0,0)
    responses=[]
    for w in (u,v):
        indirect=(call(w,0)-call(-w,0))/2
        direct=call(0,w)-original
        responses.extend([indirect,direct])
    return original,torch.stack(responses,-1)


def span(cols,kind):
    a,b,c,d=cols.unbind(-1)
    shared=[a+b,c+d]
    if kind=='tied':
        return torch.stack(shared,-1)
    if kind=='one':
        return torch.stack([*shared,(a-c)-(b-d)],-1)
    return cols


def fit(cols,residual,radius):
    x=cols.flatten(0,-2)
    gram=x.T@x
    scores=x.T@residual.flatten()
    coef=torch.linalg.pinv(gram,hermitian=True,rtol=1e-9)@scores
    proj=x@coef
    return coef*(radius/proj.square().mean().sqrt().clamp_min(1e-16)),proj.norm()


def writes(coef,u,v,kind):
    if kind=='untied':
        a,b,c,d=coef
        return a*u+c*v,b*u+d*v
    avg=coef[0]*u+coef[1]*v
    diff=coef[2]*(u-v) if kind=='one' else 0
    return avg+diff,avg-diff


def run(t):
    banks={'eight':shared(t),'twelve':native_bank(t)}
    exclude=set().union(*(b[0] for b in banks.values()))
    ids,z,raw=training_data(t,exclude)
    m=model_for(t,raw.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    w=torch.cat((head.weight,head.bias[:,None]),1).detach().double()
    tests={k:test_bank(m,b,w) for k,b in banks.items()}
    out=[]
    for seed in (1627,2999,4969,7481):
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        h,a=windows(z[order[:64]],raw[order[:64]])
        u,v=pack(m,h,a,w,h[:,3])
        with torch.no_grad():
            feat,_=setup(m,h,a)
            frame=(h[:,2].double()-feat@w.T).T@feat/len(feat)
            h,a=windows(z[order[64:]],raw[order[64:]])
            cal=predictor(m,h,a,w)
            base=cal(0,0)
            residual=h[:,3].double()-base
            radius=.05*residual.square().mean().sqrt()
            small=radius/((cal(1e-4*(u+v),1e-4*(u+v))-base)/1e-4).square().mean().sqrt()
            u,v=small*u,small*v
            frame=small*frame
            _,cols=motions(cal,u,v)
            updates={}
            for kind,mode in [('tied','tied'),('one','one'),('untied','untied'),('wrong','one')]:
                target=residual if kind!='wrong' else h[:,3].reshape(-1,3,h.shape[-1]).roll(1,0).reshape_as(base)-base
                coef,_=fit(span(cols,mode),target,radius)
                one,two=writes(coef,u,v,mode)
                for _ in range(2):
                    factor=radius/(cal(one,two)-base).square().mean().sqrt().clamp_min(1e-16)
                    one,two=one*factor,two*factor
                updates[kind]=(one,two)
            frame_col=(cal(frame,frame)-cal(-frame,-frame))/2
            three=torch.cat((span(cols,'tied'),frame_col[...,None]),-1)
            coef,_=fit(three,residual,radius)
            delta=coef[0]*u+coef[1]*v+coef[2]*frame
            for _ in range(2):
                delta=delta*radius/(cal(delta,delta)-base).square().mean().sqrt().clamp_min(1e-16)
            updates['three_tied']=(delta,delta)
            row={}
            for k,(_,y,physical,call) in tests.items():
                base,cols=motions(call,u,v)
                r=y-base
                energy=r.square().mean()
                desired=.05*energy.sqrt()
                oracle={}
                for kind in ('tied','one','untied'):
                    _,projected=fit(span(cols,kind),r,desired)
                    # At fixed RMS, the projected target length is the optimal inner product.
                    oracle[kind]=float(100*(2*desired*projected/(r.numel()**.5)-desired.square())/energy)
                row[k]=dict(oracle=oracle,base=r.square().mean((1,2)).tolist(),score={})
                for name,pair in updates.items():
                    q=call(*pair)
                    row[k][name]=(q-y).square().mean((1,2)).tolist()
                    cost=(q[:,:,None]-y[:,None]).square().mean(-1)
                    row[k]['score'][name]=scoring(cost.numpy(),physical)
            out.append(row)
    (HERE/f'role-span-{t}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
