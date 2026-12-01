"""A held-out branch reveals start-local coordinate bias. Can a logged clip supply a useful local metric?"""
import json
import sys
import numpy as np
import torch

from action_plane_summary import summarize
from equal_loss_geometry import logged_states
from goal_log_odds import rollout
from method_pilot import HERE,SEEDS
from native_twelve_geometry import native_bank
from state_role_intervention import role_data,fit_reader
from task_units import decode_state,error_units
from witness_switch import pair_metrics


def differences(task,a,b):
    v=(a-b).copy()
    if task in ('pusht','reacher'):
        sl=slice(4,5) if task=='pusht' else slice(None)
        v[...,sl]=np.arctan2(np.sin(v[...,sl]),np.cos(v[...,sl]))
    return v


def local_samples(task,z,s,ids):
    x=z[ids].double()
    state=s[ids].numpy()
    row,t0,t1=np.where(np.isfinite(state[:,:,0])[:,:,None]&np.isfinite(state[:,:,0])[:,None,:]&
                        (np.arange(6)[None,:]>=np.arange(6)[:,None]+2))
    target=differences(task,decode_state(task,state[row,t1]),decode_state(task,state[row,t0]))
    return x[row,t0],x[row,t1]-x[row,t0],torch.from_numpy(target)


def local_map(task,z,s,fit,cal,mode,seed):
    h,x,y=local_samples(task,z,s,fit)
    hc,xc,yc=local_samples(task,z,s,cal)
    if mode=='shuffled':
        h=h[torch.randperm(len(h),generator=torch.Generator().manual_seed(seed+911))]
    scale=y.square().mean(0).sqrt().clamp_min(1e-6)
    bw=torch.pdist(h).square().median().clamp_min(1e-8)
    energy=x.square().sum(-1).mean().clamp_min(1e-8)
    def kernel(c,v):
        dot=(v.double()@x.T)/energy
        return dot if mode=='constant' else dot*torch.exp(-torch.cdist(c.double(),h).square()/bw)
    gram=kernel(h,x)
    vals,vec=torch.linalg.eigh(gram)
    vals.clamp_min_(0)
    rhs=vec.T@y
    held=kernel(hc,xc)@vec
    options=[]
    for lam in (.001,.01,.1,1.,10.):
        weights=rhs/(vals[:,None]+lam)
        options.append((float((((held@weights-yc)/scale).square().mean())),lam,weights))
    loss,lam,weights=min(options,key=lambda v:v[0])
    weights=vec@weights
    def predict(anchor,endpoint):
        n,k,d=endpoint.shape
        base=anchor[:,None].expand_as(endpoint).reshape(-1,d)
        return (kernel(base,(endpoint-anchor[:,None]).reshape(-1,d))@weights).reshape(n,k,-1).numpy()
    return predict,lam,loss


@torch.no_grad()
def run(task):
    ids,z,states,m,_=role_data(task)
    full=logged_states(task)
    test,h,prev,commands,y,gold=native_bank(task)
    assert set(test).isdisjoint(ids)
    q=rollout(m,h,prev,commands)
    with np.load(HERE/f'native-twelve-{task}.npz') as bank:
        truth=bank['state']
    stats={}
    local={}
    result={'test':test,'seeds':{}}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,cal=order[:72],order[72:92]
        def paired(ix):
            ok=torch.isfinite(states[ix]).all(-1)
            return z[ix,3:][ok],states[ix][ok]
        x,s=paired(fit)
        xc,sc=paired(cal)
        O,_=fit_reader(x,s,xc,sc)
        read=lambda x:decode_state(task,O(x))
        oy,op=read(y),read(q)
        err=differences(task,oy,truth)
        accum={}
        for r in range(y.shape[1]):
            # No evaluated candidate or goal is the donor. Its outcome is privileged.
            keep=np.arange(y.shape[1])!=r
            e=err[:,r:r+1]
            foreign=np.roll(e,1,axis=0)
            bias=(len(e)*e.mean(0,keepdims=True)-e)/(len(e)-1)
            ref=gold[:,keep][:,:,keep]
            for k,a,b in [('same',op,oy),('exact_goal',op,truth),('exact_candidate',truth,oy),
                          ('goal_local',op-e,truth),('goal_foreign',op-foreign,truth),('goal_global',op-bias,truth),
                          ('candidate_local',truth,oy-e),('candidate_foreign',truth,oy-foreign),('candidate_global',truth,oy-bias)]:
                cc=error_units(task,a[:,keep,None],b[:,None,keep],local=True)
                got=pair_metrics(cc,ref)
                if k not in accum:
                    accum[k]=np.zeros((2,len(test)))
                accum[k]+=np.array([got['correct'],got['trials']])
        for k,(num,den) in accum.items():
            stats.setdefault(k,[]).append({'correct':num.tolist(),'trials':den.tolist()})
        def save(k,a,b):
            dist=error_units(task,a[:,:,None],b[:,None],local=True)
            local.setdefault(k,[]).append(pair_metrics(dist,gold))
        save('absolute',op,oy)
        basecost=(q.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
        local.setdefault('native',[]).append(pair_metrics(basecost,gold))
        setters={}
        for mode in ('constant','context','shuffled'):
            f,reg,loss=local_map(task,z,full,fit,cal,mode,seed)
            save(mode,f(h[:,1],q),f(h[:,1],y))
            setters[mode]=[reg,loss]
        result['seeds'][str(seed)]=setters
    result['oracle']={ref:summarize(stats,ref) for ref in ('same','exact_goal','exact_candidate','goal_foreign','candidate_foreign','goal_global','candidate_global')}
    result['logged']={ref:summarize(local,ref)['context'] for ref in local if ref!='context'}
    (HERE/f'query-origin-state-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,result['oracle']['exact_goal']['goal_local'],result['logged']['constant'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
