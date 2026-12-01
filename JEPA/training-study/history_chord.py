"""Can the realized future teach a correction along two legal forecasts' disagreement?"""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from protected_response import physical
from witness_switch import pair_metrics


def energy(x):
    return x.square().sum(-1)


def dot(x,y):
    return (x*y).sum(-1)


def direction(model,h,a):
    p=model.predict(h,a)[:,-1]
    q=model.predict(h[:,-1:],a[:,-1:])[:,-1]
    d=q-p
    motion=p-h[:,-1]
    features=torch.stack((torch.ones_like(d[:,0]),d.square().mean(-1).sqrt(),
                          F.cosine_similarity(d,motion),motion.square().mean(-1).sqrt(),
                          (h[:,-1]-h[:,0]).square().mean(-1).sqrt(),
                          F.cosine_similarity(d,h[:,-1]-h[:,0])),1)
    return p,d,features


@torch.no_grad()
def labels(read,p,d,mid,y):
    mass=energy(d)
    alpha=dot(mid-p,d)/mass.clamp_min(1e-12)
    b=p+alpha[:,None]*d
    hi,lo=read(b+d),read(b-d)
    torch.testing.assert_close(energy(b+d-mid),energy(b-d-mid),rtol=2e-4,atol=3e-5)
    v,s=(hi+lo)/2,(hi-lo)/2
    advance=(dot(s,y-v)/(mass+energy(s)).clamp_min(1e-12)).clamp(-1,1)
    loerr,hierr=energy(lo-y),energy(hi-y)
    return alpha,advance,loerr,hierr


def run(task):
    sets=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([v[i] for v in sets]) for i in (0,1))
    ids=np.concatenate([v[2] for v in sets])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    a=m.action_encoder(u).detach()
    origins,h,prefix,branch,mid,follow,y,dist=physical(task,set(ids))
    n,k,d=mid.shape
    pre=h.repeat_interleave(k,0)
    act=torch.cat((prefix.repeat_interleave(k,0),branch.reshape(n*k,1,-1)),1)
    later=m.action_encoder(torch.cat((act[:,1:],follow.repeat_interleave(k,0)),1))

    def make_reader(context,ac):
        return lambda v:m.predict(torch.cat((context,v[:,None]),1),ac)[:,-1]

    rows=[]
    for l in (2,3):
        for t in range(5-l):
            past=z[:,t:t+l]
            ac=a[:,t:t+l]
            after=a[:,t+1:t+l+1] if l==3 else a[:,t:t+l+1]
            context=past[:,-2:]
            read=make_reader(context,after)
            p,axis,feat=direction(m,past,ac)
            target=z[:,t+l]
            goal=z[:,t+l+1]
            f,step,_,_=labels(read,p,axis,target,goal)
            rows.append((p,axis,feat,target,goal,f,step,context,after))
    test_p,test_axis,test_feat=direction(m,pre,m.action_encoder(act))
    test_read=make_reader(pre[:,1:],later)
    foot,adv,negative,positive=labels(test_read,test_p,test_axis,mid.flatten(0,1),y.flatten(0,1))
    def per_start(v):
        return v.reshape(n,k).mean(1).tolist()
    def evaluate(coef):
        state=test_p+coef[:,None]*test_axis
        end=test_read(state).reshape_as(y)
        cost=(end.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
        result=pair_metrics(cost.detach().numpy(),dist)
        result.update(end=per_start(energy(end-y)),middle=per_start(energy(state-mid.flatten(0,1))))
        return result
    out={'ids':ids.tolist(),'test':origins,'native':evaluate(0*foot),
         'oracle_foot':evaluate(foot),'oracle_secant':evaluate(foot+adv),
         'sign':{'gap':per_start((positive-negative).abs()),'average':per_start((positive+negative)/2)},
         'seeds':{}}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,cal=order[:80],order[80:]
        def matrix(j,ix):
            return torch.cat([v[j][ix] for v in rows])
        feats=matrix(2,fit)
        mu,std=feats.mean(0),feats.std(0).clamp_min(1e-6)
        mu[0],std[0]=0,1
        norm=lambda v:((v-mu)/std).clamp(-6,6)
        X=norm(feats).double()
        w=energy(matrix(1,fit)).double()
        w=w/w.mean().clamp_min(1e-10)
        gram=X.T@(w[:,None]*X)
        reg=torch.eye(len(gram),dtype=gram.dtype)*(.01*w.sum())
        alpha,shift=matrix(5,fit),matrix(6,fit)
        def solve(target):
            return torch.linalg.solve(gram+reg,X.T@(w*target.double())).float()
        wrong=torch.cat([v[6][fit].roll(1,0) for v in rows])
        models={key:solve(target) for key,target in [('middle',alpha),('future',alpha+shift),('wrong',alpha+wrong)]}
        # Strong control: optimize the same coefficient model on the actual
        # nonlinear two-step readout. Use its middle fit as a common warm start.
        beta=models['middle'].clone().requires_grad_()
        opt=torch.optim.LBFGS([beta],max_iter=22,line_search_fn='strong_wolfe')
        def scores(b,ix,scale=1.):
            losses=[]
            for p,axis,f,target,goal,_,_,context,after in rows:
                pred=p[ix]+(norm(f[ix])@b*scale).clamp(-4,4)[:,None]*axis[ix]
                end=make_reader(context[ix],after[ix])(pred)
                losses.append((pred-target[ix]).square().mean()+(end-goal[ix]).square().mean())
            return torch.stack(losses).mean()
        def closure():
            opt.zero_grad()
            loss=scores(beta,fit)
            loss.backward()
            return loss
        opt.step(closure)
        models['two']=beta.detach()
        result={}
        with torch.no_grad():
            for name,b in models.items():
                scales=(0.,.25,.5,1.)
                scale=min(scales,key=lambda s:float(scores(b,cal,s)))
                coef=(norm(test_feat)@b*scale).clamp(-4,4)
                r=evaluate(coef)
                # Predict the signed *additional* change around the true foot.
                # A fair tie (zero) earns half credit on non-tied pairs.
                signed=norm(test_feat)@(b-models['middle'])
                r.update(scale=scale,coef=b.tolist(),
                         sign=per_start(.5+.5*signed.sign()*(negative-positive).sign()),
                         signed_gain=per_start((negative-positive)*signed.sign()/2))
                result[name]=r
        out['seeds'][str(seed)]=result
    (HERE/f'history-chord-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
