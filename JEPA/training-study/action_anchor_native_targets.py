"""How much more accurate is a one-label pseudo-target than the native one-step student?"""
import json
import sys

import numpy as np
import torch

from forecast_rotation import branch
from method_pilot import HERE,model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


@torch.no_grad()
def measure(model,bank):
    ids,h,pre,acts,y,_=bank
    n,k=acts.shape[:2]
    mid=model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
    real=h[:,2]
    def read(state):
        return branch(model,h,pre,acts,state).double()
    p,z=read(mid),read(real)
    y=y.double()
    r=z-y
    native=r.square().mean((1,2))
    chord=p-z
    w=(((p-y)*chord).sum(-1)/chord.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
    endpoints=y[:,None]-y[:,:,None]
    delta=z[:,None]-z[:,:,None]
    change=p[:,None]-p[:,:,None]-delta
    pair=(delta-endpoints).square().mean(-1)
    observed=pair.sum((1,2))/(k*(k-1))
    variance=(r-r.mean(1,keepdim=True)).square().mean((1,2))
    torch.testing.assert_close(observed,2*k/(k-1)*variance)
    approx=((endpoints-delta)*change).sum(-1)/change.square().sum(-1).clamp_min(1e-25)
    segment=(delta+approx.clamp(0,1)[:,:,:,None]*change-endpoints).square().mean(-1)
    grid=[]
    for s in np.linspace(0,1,21):
        v=read(mid+float(s)*(real-mid))
        grid.append((v[:,None]-v[:,:,None]-endpoints).square().mean(-1))
    grid=torch.stack(grid)
    same_anchor=grid.sum(-1).amin(0).sum(-1)/(k*(k-1))
    pairwise=grid.amin(0).sum((1,2))/(k*(k-1))
    fitted=[]
    for a in range(k):
        u=read(mid+w[:,a,None].to(mid)*(real-mid))
        fitted.append((u-u[:,a:a+1]-endpoints[:,a]).square().mean(-1).sum(1)/(k-1))
    fitted=torch.stack(fitted).mean(0)
    assert (same_anchor+1e-12>=pairwise).all()
    def pct(ref,v):
        return ratios(100*(ref-v).numpy(),ref.numpy())
    metrics={name:pct(native,v) for name,v in
             [('fitted',fitted),('offset',observed),('grid_same',same_anchor),('grid_pair',pairwise),
              ('chord_pair',segment.sum((1,2))/(k*(k-1)))]}
    room=pct(observed,pairwise)
    return {'ids':ids,'actions':k,'vs_native':metrics,'oracle_grid_gain_over_offset':room,
            'fraction_of_starts_offset_better':float((observed<native).double().mean()),
            'threshold_common_dominates':float(((r.mean(1).square().mean(-1)) >
                                               (k+1)/(k-1)*variance).double().mean())}


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        panels=test_sets(task,set())
        model=model_for(task,panels['shared'][3].shape[-1]//5).eval().requires_grad_(False)
        out={tag:measure(model,panels[tag]) for tag in ('shared','natural')}
        (HERE/f'action-anchor-native-targets-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,{tag:v['vs_native'] for tag,v in out.items()},flush=True)
