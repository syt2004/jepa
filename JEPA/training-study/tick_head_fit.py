"""Fit the exact linear last-layer update implied by virtual command supervision."""
import json
import numpy as np
import torch
from action_moment import collect
from fork_switch_fit import rollout
from method_pilot import HERE,model_for
from tick_supervision import combine,commands
from witness_switch import pair_metrics


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        ids,dist=f['groups'],f['dist']
    test,cal,fit=np.split(np.random.default_rng(2112701).permutation(len(z)),[60,85])
    model=model_for('pusht',2).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    weight,bias=head.weight.clone(),head.bias.clone()
    n,k=u.shape[:2]
    start=z[:,:1].expand_as(z)
    def native(ix):
        return torch.cat([rollout(model,start[i],u[i])[1] for i in np.array_split(ix,(len(ix)+11)//12)]).double()
    def measurement(p,ix):
        cost=(p[:,:,None]-y[ix,None].double()).square().mean(-1).numpy()
        return pair_metrics(cost,dist[ix])
    def output(x):
        return x@weight.double().T+bias.double()
    banks={m:[] for m in ('point','odd','permuted','half','even')}
    for s,a in zip(start.split(12),u.split(12)):
        raw=a.flatten(0,1)
        context=s.reshape(len(raw),1,-1)
        code=model.action_encoder(raw)
        for j in range(4):
            e=model.predict(context[:,-3:],code[:,max(j-2,0):j+1])[:,-1:]
            context=torch.cat((context,e),1)
        for mode in ('odd','permuted'):
            fs=[collect(model,context[:,-3:],model.action_encoder(torch.cat((raw[:,-3:-1],last),1))).reshape(len(s),k,-1).double()
                for last in commands(raw[:,-1:],mode)]
            banks[mode].append(combine(*fs,mode))
            if mode=='odd':
                for arm in ('point','half','even'):
                    banks[arm].append(combine(*fs,arm))
    banks={m:torch.cat(v) for m,v in banks.items()}
    base=output(banks['point'])
    torch.testing.assert_close(base[test],native(test),atol=1e-5,rtol=1e-5)
    out={'fit':ids[fit].tolist(),'cal':ids[cal].tolist(),'test':ids[test].tolist(),'native':measurement(base[test],test),'arms':{}}
    for mode,feat in banks.items():
        x=feat[fit].flatten(0,1)
        r=(y[fit]-output(feat[fit])).flatten(0,1)
        mx,mr=x.mean(0),r.mean(0)
        l,s,v=torch.linalg.svd(x-mx,full_matrices=False)
        rhs=l.T@(r-mr)
        options=[(0.,torch.zeros_like(weight.T),torch.zeros_like(bias))]
        for ridge in (.1,1.,10.,100.):
            dw=v.T@((s/(s.square()+ridge*s.square().mean()))[:,None]*rhs)
            options.append((ridge,dw.float(),(mr-mx@dw).float()))
        best={}
        for ridge,dw,db in options:
            head.weight.copy_(weight+dw.T)
            head.bias.copy_(bias+db)
            p=native(cal)
            loss=float((p-y[cal]).square().mean())
            switch=-sum(measurement(p,cal)['correct'])
            for rule,value in [('mse',loss),('switch',switch)]:
                if rule not in best or best[rule][0]>value:
                    best[rule]=value,ridge,dw,db
        row={}
        for rule,(_,ridge,dw,db) in best.items():
            head.weight.copy_(weight+dw.T)
            head.bias.copy_(bias+db)
            p=native(test)
            row[rule]={'ridge':ridge,'physical':measurement(p,test),'mse':(p-y[test]).square().mean((1,2)).tolist()}
        out['arms'][mode]=row
        head.weight.copy_(weight)
        head.bias.copy_(bias)
    (HERE/'tick-head-pusht.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
