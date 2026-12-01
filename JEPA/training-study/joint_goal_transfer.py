"""Can an existing prediction head fit a fixed, opponent-consistent repair label?"""
import json
import numpy as np
import torch
from fork_switch_fit import rollout
from joint_goal_cost import shared_projection
from method_pilot import HERE,model_for
from witness_switch import pair_metrics


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        dist,ids=f['dist'],f['groups']
    model=model_for('pusht',2).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    w,b=head.weight.clone(),head.bias.clone()
    def features(ix):
        v=[rollout(model,z[s,:1].expand_as(z[s]),u[s]) for s in np.array_split(ix,(len(ix)+11)//12)]
        return tuple(torch.cat([x[j] for x in v]).double() for j in (0,1))
    x,p=features(np.arange(len(y)))
    y=y.double()
    applied=shared_projection(p,y)-p
    residual=y-p
    def score(terminal,ix):
        c=(terminal[:,:,None]-y[ix,None]).square().mean(-1).numpy()
        return pair_metrics(c,dist[ix])
    test,cal,fit=np.split(np.random.default_rng(2112701).permutation(len(y)),[60,85])
    train_x=x[fit].flatten(0,1)
    mu=train_x.mean(0)
    uu,ss,vv=torch.linalg.svd(train_x-mu,full_matrices=False)
    out={'fit':ids[fit].tolist(),'cal':ids[cal].tolist(),'test':ids[test].tolist(),
         'native':score(p[test],test),'arms':{}}
    for name,label in [('exact',applied),('point',residual)]:
        train=label[fit].flatten(0,1)
        avg=train.mean(0)
        targets=uu.T@(train-avg)
        options=[]
        for reg in (.001,.01,.1,1.,10.):
            penalty=reg*(train_x-mu).square().sum(1).mean()
            delta=vv.T@((ss/(ss.square()+penalty))[:,None]*targets)
            bias=avg-mu@delta
            for a in (.25,.5,1.):
                options.append((reg,a,a*delta,a*bias))
        options.insert(0,(0.,0.,torch.zeros_like(delta),torch.zeros_like(bias)))
        err=[]
        accuracy=[]
        for _,_,delta,bias in options:
            change=x[cal]@delta+bias
            err.append(float((change-label[cal]).square().mean()))
            head.weight.copy_(w+delta.T.float())
            head.bias.copy_(b+bias.float())
            pred=features(cal)[1]
            accuracy.append(sum(score(pred,cal)['correct']))
        def fraction(t,m):
            return 1-float((t-m).square().sum()/t.square().sum().clamp_min(1e-14))
        row={}
        for selection,idx in [('fit_label',int(np.argmin(err))),('switch',int(np.argmax(accuracy)))]:
            reg,a,delta,bias=options[idx]
            change=x[test]@delta+bias
            t=label[test]
            def centered(v):
                return v-v.mean(1,keepdim=True)
            head.weight.copy_(w+delta.T.float())
            head.bias.copy_(b+bias.float())
            row[selection]={'reg':reg,'scale':a,'energy_explained':fraction(t,change),
                'contrast_explained':fraction(centered(t),centered(change)),
                'joint_contrast_explained':fraction(centered(applied[test]),centered(change)),
                'terminal':score(p[test]+change,test),'recursive':score(features(test)[1],test)}
        head.weight.copy_(w)
        head.bias.copy_(b)
        out['arms'][name]=row
    (HERE/'joint-goal-transfer.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
