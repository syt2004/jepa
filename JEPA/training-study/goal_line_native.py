"""Realized pair repairs evaluated at other goals; logged writer updates of matched size."""
import itertools
import json
import sys
import numpy as np
import torch

from goal_line_quotient import nearest_equivalent,goal_loss
from interaction_writer_gradient import writer
from method_pilot import HERE,ROOT,panel,model_for,SEEDS
from trace_offset import test_sets
from witness_switch import pair_metrics


def pair_oracle(p,y,d):
    n,k,_=p.shape
    pairs=list(itertools.combinations(range(k),2))
    i,j=torch.tensor(pairs).T
    pred=torch.stack((p[:,i],p[:,j]),2).flatten(0,1)
    true=torch.stack((y[:,i],y[:,j]),2).flatten(0,1)
    eq=nearest_equivalent(pred,true)
    center=true.mean(1)
    chord=true[:,1]-true[:,0]
    axis=torch.nn.functional.normalize(chord,dim=-1)
    goals=y[:,None].expand(-1,len(i),-1,-1).flatten(0,1)
    off=goals-center[:,None]
    orth=off-(off*axis[:,None]).sum(-1,keepdim=True)*axis[:,None]
    slope=(eq[:,1]-eq[:,0])-chord
    gap=lambda pts:(pts[:,1,None]-goals).square().sum(-1)-(pts[:,0,None]-goals).square().sum(-1)
    torch.testing.assert_close(gap(eq)-gap(true),-2*(slope[:,None]*orth).sum(-1),atol=2e-7,rtol=1e-6)
    away=(orth.square().sum(-1)/off.square().sum(-1).clamp_min(1e-14)).reshape(n,len(i),k).numpy()
    ratio=(eq-pred).norm(dim=(1,2))/(true-pred).norm(dim=(1,2)).clamp_min(1e-12)
    matched=pred+ratio[:,None,None]*(true-pred)
    out={'fraction':((eq-pred).square().sum((1,2)).reshape(n,-1).sum(1)/
                     (true-pred).square().sum((1,2)).reshape(n,-1).sum(1).clamp_min(1e-12)).tolist()}
    # An ordinary world model emits only one endpoint per plan. Pool edits
    # across opponents, and test a stricter split excluding all four evaluated
    # actions/goals from the set of opponents used to construct each edit.
    changes=(eq-pred).reshape(n,len(i),2,-1)
    grid=p.new_zeros(n,k,k,p.shape[-1])
    grid[:,i,j]=changes[:,:,0]
    grid[:,j,i]=changes[:,:,1]
    common=grid.sum(2)/(k-1)
    spread=grid-common[:,:,None]
    spread[:,torch.arange(k),torch.arange(k)]=0
    out['opponent_fraction']=(spread.square().sum((1,2,3))/grid.square().sum((1,2,3)).clamp_min(1e-14)).tolist()
    def equal_budget(delta,q,y):
        scale=delta.norm(dim=-1,keepdim=True)/(y-q).norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return q+scale*(y-q)
    def decide(q,y,physical):
        cost=(q[:,:,None]-y[:,None]).square().mean(-1).numpy()
        return pair_metrics(cost,physical)
    out['pooled']=decide(p+common,y,d)
    out['pooled_matched']=decide(equal_budget(common,p,y),y,d)
    totals={key:np.zeros((2,n)) for key in ('support_pooled','support_matched')}
    for held in itertools.combinations(range(k),4):
        h=list(held)
        support=[k0 for k0 in range(k) if k0 not in h]
        delta=grid[:,h][:,:,support].mean(2)
        for label,q in [('support_pooled',p[:,h]+delta),('support_matched',equal_budget(delta,p[:,h],y[:,h]))]:
            result=decide(q,y[:,h],d[:,h][:,:,h])
            totals[label]+=np.array([result['correct'],result['trials']])
    for label,v in totals.items():
        out[label]={'correct':v[0].tolist(),'trials':v[1].tolist()}
    for tag,est in [('original',pred),('exact',eq),('point',true),('matched',matched)]:
        q=est.unflatten(0,(n,len(i)))
        costs=(q[:,:,:,None]-y[:,None,None]).square().mean(-1)
        diff=(costs[:,:,1]-costs[:,:,0]).numpy()
        stats=np.zeros((2,n))
        bands=np.zeros((2,2,n))
        for b,(a,c) in enumerate(pairs):
            phys=d[:,c]-d[:,a]
            g,h=np.array(list(itertools.combinations([s for s in range(k) if s not in (a,c)],2))).T
            keep=(phys[:,g]*phys[:,h]<0)&(np.minimum(abs(phys[:,g]),abs(phys[:,h]))>.01)
            credit=(1+np.sign(phys)*np.sign(diff[:,b]))/2
            stats[0]+=(keep*credit[:,g]*credit[:,h]).sum(1)
            stats[1]+=keep.sum(1)
            # Both scored goals must be close for the line certificate to apply.
            # Split separately inside each start/action-pair without using outcomes.
            far=np.maximum(away[:,b,g],away[:,b,h])
            near=far<=np.median(far,axis=1,keepdims=True)
            for jband,valid in enumerate((near,~near)):
                bands[jband,0]+=(valid*keep*credit[:,g]*credit[:,h]).sum(1)
                bands[jband,1]+=(valid*keep).sum(1)
        out[tag]=dict(correct=stats[0].tolist(),trials=stats[1].tolist())
        out[tag]['bands']=[dict(correct=s[0].tolist(),trials=s[1].tolist()) for s in bands]
    return out


def run(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=[torch.cat([p[i] for p in parts]) for i in (0,1)]
    ids=np.concatenate([p[2] for p in parts])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    ac=m.action_encoder(u.unfold(1,3,1).transpose(2,3).flatten(0,1))
    p,keys=writer(m,x,ac)
    def read(h,mid,a):
        return m.predict(torch.cat((h[:,:2],mid[:,None]),1),a)[:,-1]
    banks=test_sets(task,set(ids))
    out={'train':ids.tolist(),'panels':{},'fits':{}}
    test={}
    with torch.no_grad():
        for name,(held,h,pre,opts,y,d) in banks.items():
            n,k=opts.shape[:2]
            mid,f=writer(m,h,m.action_encoder(pre))
            cmd=torch.cat((pre.repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1)
            a=m.action_encoder(cmd)
            h=h.repeat_interleave(k,0)
            test[name]=(n,k,h,mid,f,a,y,d)
            q=read(h,mid.repeat_interleave(k,0),a).reshape_as(y)
            out['panels'][name]=dict(ids=held,**pair_oracle(q.double(),y.double(),d))
    groups=torch.arange(len(x)).reshape(-1,3)
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        tr,cal=groups[order[:80]].flatten(),groups[order[80:]].flatten()
        by_mode={}
        for mode in ('point','exact','exact_scale','constraints'):
            mid=p[tr].detach().requires_grad_()
            q=read(x[tr],mid,ac[tr])
            loss=goal_loss(mid,q,x[tr,2],x[tr,3],mode)
            grad,=torch.autograd.grad(loss,mid)
            direction=(keys[tr].T@grad.double())
            # Match RMS movement of the written state on training clips, then
            # select step on the same factual point-prediction loss for all arms.
            scale=(p[tr]-x[tr,2]).square().mean().sqrt()/(keys[tr]@direction).square().mean().sqrt().clamp_min(1e-12)
            direction=direction*scale
            with torch.no_grad():
                def risk(alpha):
                    mid=p[cal]-alpha*(keys[cal]@direction).float()
                    end=read(x[cal],mid,ac[cal])
                    return float((mid-x[cal,2]).square().mean()+(end-x[cal,3]).square().mean())
                alpha=min((0.,.0625,.125,.25,.5,1.),key=risk)
                row={'step':alpha}
                for name,(n,k,h,mid,f,a,y,d) in test.items():
                    moved=mid-alpha*(f@direction).float()
                    q=read(h,moved.repeat_interleave(k,0),a).reshape_as(y).double()
                    cost=(q[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
                    row[name]=pair_metrics(cost,d)
                by_mode[mode]=row
        out['fits'][str(seed)]=by_mode
    (HERE/f'goal-line-native-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


@torch.no_grad()
def logged_push():
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        groups=f['groups']
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        d=f['dist']
        identical=(f['hashes']==f['hashes'][:,:1]).all(1)
    m=model_for('pusht',2).eval().requires_grad_(False)
    n,k=z.shape[:2]
    def predict(path,cmd):
        ac=m.action_encoder(cmd)
        for j in range(cmd.shape[1]):
            ret=m.predict(path[:,-3:],ac[:,max(0,j-2):j+1])[:,-1:]
            path=torch.cat((path,ret),1)
        return path[:,-1]
    # All choices originate from exactly the same input pixels in the planner.
    ctx=z[:,:1].expand_as(z).reshape(n*k,1,-1)
    p=torch.cat([predict(h,a) for h,a in zip(ctx.split(48),u.flatten(0,1).split(48))]).reshape_as(y)
    out={'ids':groups.tolist(),'same_image':identical.tolist(),'stats':pair_oracle(p.double(),y.double(),d)}
    (HERE/'goal-line-logged-pusht.json').write_text(json.dumps(out,allow_nan=False))
    print('five-step PushT:',n,'measured reset groups',int(identical.sum()),'byte-identical image groups',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for t in sys.argv[1:]:
        if t=='logged':
            logged_push()
        else:
            run(t)
