"""Can pre-forecast information predict physical action-contrast errors on unseen starts?"""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, ROOT, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def project(train,dim):
    avg=train.mean(0)
    _,s,v=torch.linalg.svd(train-avg,full_matrices=False)
    basis=v[:dim].T*(len(train)**.5/s[:dim].clamp_min(1e-8))
    return lambda x:(x-avg)@basis


def ridge(x,y):
    return torch.linalg.solve(x.T@x+torch.eye(x.shape[1],dtype=x.dtype)*(.03*len(x)),x.T@y)


def bias(source,target,query):
    scale=torch.pdist(source).square().median().clamp_min(1e-10)
    k=torch.exp(-torch.cdist(source,source).square()/scale)
    k.diagonal().add_(1.)
    w=torch.exp(-torch.cdist(query,source).square()/scale)
    return target.mean(0)+w@torch.linalg.solve(k,target-target.mean(0))


def inputs(m,h,u):
    a=m.action_encoder(u)
    mid=m.predict(h[:,:2],a[:,:2])[:,-1]
    q=m.predict(torch.cat((h[:,:2],mid[:,None]),1),a)[:,-1]
    key=torch.cat([x.double()/x.shape[1]**.5 for x in
                   (h[:,:2].flatten(1),u[:,:2].flatten(1),mid)],1)
    return q.double(),(mid-h[:,2]).double(),key,mid.double(),u[:,2].double()


def design(x,a,e):
    cross=lambda h:(h[:,:,None]*a[:,None]).flatten(1)
    base=torch.cat((torch.ones_like(x[:,:1]),x,a,cross(x),e),1)
    return base,cross(e)


@torch.no_grad()
def run(task):
    chunks=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    ids=np.concatenate([p[2] for p in chunks])
    z,u=[torch.cat([p[i] for p in chunks]) for i in (0,1)]
    assert len(ids)==len(set(ids))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    a=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    pred,error,key,middle,action=inputs(m,x,a)
    residual=x[:,3].double()-pred
    order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(71274))
    folds=[v.reshape(-1) for v in torch.arange(len(x)).reshape(-1,3)[order].chunk(4)]
    pred_error=torch.empty_like(error)
    for val in folds:
        train=~torch.isin(torch.arange(len(x)),val)
        pred_error[val]=bias(key[train],error[train],key[val])
    xp,ap=project(middle,2),project(action,2)
    models={}
    for name,e in [('realized',error),('past',pred_error)]:
        ep=project(e,2)
        base,joint=design(xp(middle),ap(action),ep(e))
        # Learn the added interaction only after accounting for the additive
        # and state-action terms. Its fitted increment is zero for a zero coefficient.
        adjust=ridge(base,residual)
        main=torch.linalg.lstsq(base,joint).solution
        orth=joint-base@main
        mixed=ridge(orth,residual-base@adjust)
        models[name]=(ep,adjust,main,mixed)
    out={'train':ids.tolist(),'panels':{}}
    held_z,held_u,held_ids=panel(task,HERE/f'separation-holdout-{task}.npz')
    assert not set(held_ids)&set(ids)
    held=held_z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    held_a=held_u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    hq,he,hkey,hm,ha=inputs(m,held,held_a)
    out['single_log']={'ids':held_ids.tolist()}
    for name,er in [('past',bias(key,error,hkey)),('realized',he)]:
        ep,adjust,main,mixed=models[name]
        base,joint=design(xp(hm),ap(ha),ep(er))
        remainder=held[:,3].double()-(hq+base@adjust)
        delta=(joint-base@main)@mixed
        per=lambda v:v.reshape(len(held_ids),3,-1).mean((1,2)).tolist()
        out['single_log'][name]={'dot':per(remainder*delta),'power':per(delta.square()),
                                 'base':per(remainder.square()),'mixed':per((remainder-delta).square())}
    for name,(test,h,prefix,options,goals,distance) in test_sets(task,set(ids)).items():
        n,k=options.shape[:2]
        rep=h.repeat_interleave(k,0)
        commands=torch.cat((prefix.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
        q,e,ctx,mid,ac=inputs(m,rep,commands)
        actual=goals.double().flatten(0,1)
        row={'ids':test}
        expected=bias(key,error,ctx[::k]).repeat_interleave(k,0)
        row['error_prediction']={'model':(expected[::k]-e[::k]).square().mean(-1).tolist(),
                                 'mean':(error.mean(0)-e[::k]).square().mean(-1).tolist()}
        def measure(g):
            diff=(g-actual).reshape(n,k,-1)
            centered=diff-diff.mean(1,keepdim=True)
            # Each real endpoint also serves as a goal for other action pairs.
            cost=(g.reshape_as(goals)[:,:,None]-goals.double()[:,None]).square().mean(-1)
            return dict(error=centered.square().mean((1,2)).tolist(),**pair_metrics(cost.numpy(),distance))
        row['native']=measure(q)
        encoded=m.action_encoder(commands)
        for mode,shift in [('reader_past',expected),('reader_realized',e)]:
            state=(mid-shift).float()[:,None]
            if mode=='reader_realized':
                torch.testing.assert_close(state,rep[:,2:3],rtol=1e-5,atol=1e-5)
                state=rep[:,2:3]
            h_edit=torch.cat((rep[:,:2],state),1)
            moved=m.predict(h_edit,encoded)[:,-1].double()
            row[mode]=measure(moved)
            diff=(moved-q).reshape(n,k,-1)
            diff=diff-diff.mean(1,keepdim=True)
            err=(actual-q).reshape(n,k,-1)
            row[mode+'_line']={'dot':(diff*(err-err.mean(1,keepdim=True))).mean((1,2)).tolist(),
                               'power':diff.square().mean((1,2)).tolist()}
        for mode,er in [('past',expected),('realized',e)]:
            ep,adjust,main,mixed=models[mode]
            base,joint=design(xp(mid),ap(ac),ep(er))
            # The centered action-dependent increment alone can be added to
            # the native predictor or to its ordinary additive calibration.
            delta=(joint-base@main)@mixed
            baseline=q+base@adjust
            row[mode+'_base']=measure(baseline)
            row[mode+'_mixed']=measure(baseline+delta)
            row[mode+'_only']=measure(q+delta)
            def centered(v):
                v=v.reshape(n,k,-1)
                return v-v.mean(1,keepdim=True)
            correction=centered(delta)
            row[mode+'_line']={'dot':(correction*centered(actual-baseline)).mean((1,2)).tolist(),
                               'power':correction.square().mean((1,2)).tolist()}
        out['panels'][name]=row
    (HERE/f'interaction-residual-native-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
