"""Independent four-start test of a necessary condition for static quadratic credit."""
import json
import sys
import numpy as np
import torch
from credit_reciprocity import signals
from forecast_rotation import training_data
from method_pilot import HERE,model_for
from trace_offset import test_sets


def directions(r,g):
    r=r-r.mean(0)
    g=g-g.mean(0)
    cov=(r.T@r)/len(r)
    cross=(r.T@g)/len(r)
    skew=cross@cov-cov@cross.T
    _,s,v=torch.linalg.svd(skew)
    w=v[0]
    v=skew@w/s[0]
    return v.numpy(),w.numpy(),s[0].item()


def check(r,g,v,w,scale):
    n=len(r)
    i,j=np.triu_indices(n,1)
    x=(r[i]-r[j])/np.sqrt(2)
    y=(g[i]-g[j])/np.sqrt(2)
    a,b=x@v,x@w
    term=(y@x.T)*(a[:,None]*b[None,:]-b[:,None]*a[None,:])/scale
    valid=(i[:,None]!=i)&(i[:,None]!=j)&(j[:,None]!=i)&(j[:,None]!=j)
    term*=valid
    assert valid.sum()==n*(n-1)*(n-2)*(n-3)//4
    value=term.sum()/valid.sum()
    leave=[]
    for s in range(n):
        take=(i!=s)&(j!=s)
        leave.append(term[np.ix_(take,take)].sum()/((n-1)*(n-2)*(n-3)*(n-4)/4))
    se=np.std(leave,ddof=1)*(n-1)/np.sqrt(n)
    margin=1.96*se  # Large-sample jackknife interval, clustered by physical start.
    return [float(value),float(value-margin),float(value+margin)]


def run(task):
    tests=test_sets(task,set())
    ids,z,u=training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in tests.values())
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    fit=[signals(m,z[:,j:j+2],u[:,j:j+2],z[:,j+2],u[:,j+2:j+3],z[:,j+3:j+4])[1:] for j in range(3)]
    v,w,scale=directions(torch.cat([r for r,g in fit]),torch.cat([g[:,0] for r,g in fit]))
    out={}
    for tag,(ids,h,pre,cmd,y,_) in tests.items():
        _,r,g=signals(m,h[:,:2],pre,h[:,2],cmd,y)
        out[tag]={'ids':ids,'moment':check(r.numpy(),g.mean(1).numpy(),v,w,scale)}
    (HERE/f'credit-moment-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,{k:q['moment'] for k,q in out.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
