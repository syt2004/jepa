"""Use matched logged futures to attribute physical decision errors to goal reading and forecasting."""
import json
import sys
import numpy as np
import torch

from action_plane_summary import summarize
from equal_loss_geometry import logged_states
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,SEEDS,model_for
from native_twelve_geometry import native_bank
from task_units import decode_state,error_units
from witness_switch import pair_metrics


def fit_reader(x,s,xc,sc):
    x,s,xc,sc=[v.double() for v in (x,s,xc,sc)]
    bias=s.mean(0)
    sd=s.std(0).clamp_min(1e-5)
    bw=torch.pdist(x).square().median().clamp_min(1e-12)
    def kernel(v):
        return (-torch.cdist(v.double(),x).square()/bw).exp()
    mat=kernel(x)
    val=kernel(xc)
    options=[]
    for lam in (.001,.01,.1,1.):
        w=torch.linalg.solve(mat+lam*torch.eye(len(x),dtype=x.dtype),s-bias)
        loss=(((val@w+bias-sc)/sd).square().mean())
        options.append((float(loss),lam,w))
    _,lam,w=min(options,key=lambda t:t[0])
    def predict(v):
        return (kernel(v.reshape(-1,v.shape[-1]))@w+bias).reshape(*v.shape[:-1],-1).numpy()
    return predict,lam


def role_data(task):
    ids,z,u=training_data(task,set())
    states=logged_states(task)[:,3:]
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    forecasts=torch.stack([rollout(m,z[:,t:t+2],u[:,t:t+2],u[:,t+2:t+3])[:,0] for t in range(3)],1)
    return ids,z,states,m,forecasts


@torch.no_grad()
def run(task):
    ids,z,states,m,p=role_data(task)
    observed=z[:,3:]
    groups,h,prev,cmd,y,gold=native_bank(task)
    assert set(ids).isdisjoint(groups)
    q=rollout(m,h,prev,cmd)
    with np.load(HERE/f'native-twelve-{task}.npz') as f:
        truth=f['state']
    np.testing.assert_allclose(error_units(task,truth[:,:,None],truth[:,None],local=True),gold)
    rows={}
    out={'test':groups,'seed':{}}
    def record(key,a,b):
        cost=error_units(task,a[:,:,None],b[:,None],local=True)
        rows.setdefault(key,[]).append(pair_metrics(cost,gold))
    for seed in SEEDS:
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
        fit,cal=order[:72],order[72:92]
        def get(ix):
            valid=torch.isfinite(states[ix]).all(-1)
            return observed[ix][valid],p[ix][valid],states[ix][valid]
        a,b,s=get(fit)
        c,d,t=get(cal)
        obs,lo=fit_reader(a,s,c,t)
        future,lf=fit_reader(b,s,d,t)
        both,lb=fit_reader(torch.cat((a,b)),s.repeat(2,1),torch.cat((c,d)),t.repeat(2,1))
        O=lambda r:decode_state(task,obs(r))
        P=lambda r:decode_state(task,future(r))
        B=lambda r:decode_state(task,both(r))
        oy,op,fp=O(y),O(q),P(q)
        record('same',op,oy)
        record('separate',fp,oy)
        record('pooled',B(q),B(y))
        record('actual_image',oy,oy)
        record('exact_candidate',truth,oy)
        record('exact_goal',op,truth)
        record('exact_both',truth,truth)
        record('separate_exact_goal',fp,truth)
        record('actual_image_exact_goal',oy,truth)
        out['seed'][str(seed)]={'fit':ids[fit].tolist(),'cal':ids[cal].tolist(),'training_transitions':len(s),'ridge':[lo,lf,lb]}
    out['vs_same']=summarize(rows,'same')
    out['vs_pooled']=summarize(rows,'pooled')['separate']
    assert out['vs_same']['exact_both'][0]==100.
    (HERE/f'state-role-intervention-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['vs_same']['separate'],out['vs_pooled'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
