"""Can a coordinate change learned from paired frames restore a frozen transition rule?"""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE,model_for
from patch_origin_choices import Retile,VIEWS
from goal_log_odds import rollout
from trace_offset import test_sets
from action_plane_summary import summarize
from witness_switch import pair_metrics


def fit(x,y):
    # Tune the identity-centered ridge on held training trajectories, using images alone.
    def estimate(a,b,alpha):
        a,b=a.flatten(0,1).double(),b.flatten(0,1).double()
        ac=a-a.mean(0)
        gram=ac.T@ac
        eye=torch.eye(gram.shape[0],dtype=gram.dtype)
        coef=eye+torch.linalg.solve(gram+alpha*gram.trace()/len(eye)*eye, ac.T@(b-b.mean(0)-ac))
        return coef,b.mean(0)-a.mean(0)@coef
    def apply(z,params):
        return (z.double()@params[0]+params[1]).float()
    choices=(.03,.3,3.,30.)
    grid=[(float((apply(x[36:],estimate(x[:36],y[:36],alpha))-y[36:]).square().mean()),alpha) for alpha in choices]
    _,alpha=min(grid)
    params=estimate(x,y,alpha)
    return lambda z:apply(z,params),alpha


@torch.no_grad()
def run(task):
    with np.load(HERE/f'patch-margin-logs-{task}.npz') as f:
        x,y=torch.from_numpy(f['z']).unbind()
        train=set(f['ids'])
    forward,af=fit(x,y)
    reverse,ar=fit(y,x)
    wrong_f,_=fit(x,y.roll(1,0))
    wrong_r,_=fit(y.roll(1,0),x)
    df=(y-x).mean((0,1))
    d=test_sets(task,train)['natural']
    m=model_for(task,d[3].shape[-1]//5).requires_grad_(False).eval()
    with np.load(HERE/f'patch-origin-emb-{task}.npz') as f:
        native,shift=[torch.from_numpy(f['encoded'][:,list(f['views']).index(k)]) for k in ('native','x7')]
        panels={'six':(d[0],native[:,:2],shift[:,:2],native[:,3:],shift[:,3:],d[2],d[3],d[5])}
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        ids=f['ids'].tolist()
        assert set(ids).isdisjoint(train|set(d[0]))
        frames=np.concatenate((f['h'],f['goal']),1)
        flat=frames.reshape(-1,*frames.shape[2:])
        tile=Retile(m)
        z=[torch.cat([tile.encode(flat[t:t+12],*VIEWS[k]) for t in range(0,len(flat),12)]).reshape(len(frames),frames.shape[1],-1) for k in ('native','x7')]
        panels['twelve']=(ids,z[0][:,:2],z[1][:,:2],z[0][:,2:],z[1][:,2:],torch.from_numpy(f['pre']),torch.from_numpy(f['u'])[None].expand(len(ids),-1,-1),f['physical'])
    out={'regularization':[af,ar],'panels':{}}
    for tag,(ids,h0,h7,y0,y7,a,u,phys) in panels.items():
        def predict(h):
            return rollout(m,h,a,u)
        p0=predict(h0)
        p7=predict(h7)
        pairs={'native':(p0,y0),'shift':(p7,y7),'images_native':(y0,y0),'images_shift':(y7,y7),
               'map_native_forecast':(forward(p0),y7),'map_observation':(forward(y0),y7),
               'paired':(forward(predict(reverse(h7))),y7),
               'bias':(predict(h7-df)+df,y7),'shuffled':(wrong_f(predict(wrong_r(h7))),y7)}
        rows={k:[pair_metrics((p[:,:,None]-g[:,None]).square().mean(-1).numpy(),phys)] for k,(p,g) in pairs.items()}
        out['panels'][tag]={'ids':ids,'vs_shift':summarize(rows,'shift'),'vs_native':summarize(rows,'native'),
                            'paired_vs_bias':summarize(rows,'bias')['paired'],'paired_vs_shuffled':summarize(rows,'shuffled')['paired']}
    (HERE/f'patch-origin-transport-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,[(k,v['vs_shift']['paired'],v['vs_native']['paired']) for k,v in out['panels'].items()],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
