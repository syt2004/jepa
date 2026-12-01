"""Replay action blocks with identical control values; selectively cancel their time moment."""
import json
import sys

import numpy as np
import torch

from action_frame_coordinates import run as replay
from goal_log_odds import rollout
from method_pilot import HERE,model_for


def coordinates(block):
    ticks=block.double()
    clock=torch.ones_like(ticks[...,:1])
    dx=torch.cat((clock,ticks),-1)
    before=dx.cumsum(-2)-dx
    prod=before.transpose(-1,-2)@dx
    a,b=torch.triu_indices(dx.shape[-1],dx.shape[-1],1)
    return torch.cat((ticks.mean(-2),(prod-prod.transpose(-1,-2))[...,a,b]/10),-1)


def commands(base,info,model):
    left=base[:,2].astype(np.float64)
    right=np.roll(left,1,axis=0)
    mean=(left+right)/2
    step=(right-left)/4
    time=np.array([-2,-1,0,1,2])
    null=np.array([1,-2,0,2,-1])
    assert time@null==0 and np.array_equal(np.sort(null),time)
    signs=np.stack((time,-time,null,-null))
    return (mean[:,None,None]+signs[None,:,:,None]*step[:,None,None]).astype(base.dtype)


@torch.no_grad()
def run(task,offset,match=False):
    scale=1.
    if match:
        pilot=json.loads((HERE/f'control-alias-0-{task}.json').read_bytes())['groups']
        magnitude=lambda k:float(np.mean(pilot[k]['physical']))
        scale=min(1.,magnitude('cancelled')/max(magnitude('clock'),1e-15))
    def transform(base,info,model):
        u=commands(base,info,model)
        center=u.mean(2,keepdims=True)
        u[:,:2]=center[:,:2]+scale*(u[:,:2]-center[:,:2])
        return u
    ids,donors,h,pre,opts,y,state,d=replay(task,repeat=True,plane_experiment=True,order_experiment=True,
                                         donor_offset=offset,action_transform=transform if match else commands)
    u=opts.reshape(6,4,5,-1).double()
    v=coordinates(u)
    torch.testing.assert_close(v[:,2],v[:,3],atol=2e-6,rtol=1e-6)
    for first,second in ((0,1),(2,3)) if match else ((0,1),(0,2),(0,3)):
        torch.testing.assert_close(u[:,first].sort(1).values,u[:,second].sort(1).values)
    m=model_for(task,u.shape[-1]).eval().requires_grad_(False)
    q=rollout(m,h,pre,opts[None].expand(len(ids),-1,-1)).reshape(len(ids),6,4,-1).double()
    yy=y.double().reshape_as(q)
    out=dict(ids=ids,donors=[int(i) for i in donors],clock_scale=scale,alias_error=float((v[:,2]-v[:,3]).abs().max()),groups={})
    for j,key in [(0,'clock'),(2,'cancelled')]:
        l=np.arange(6)*4+j
        gap=d[:,l,l+1]
        actual=yy[:,:,j+1]-yy[:,:,j]
        pred=q[:,:,j+1]-q[:,:,j]
        visible=gap>.01
        out['groups'][key]=dict(physical=gap.tolist(),visible=visible.sum(1).tolist(),
                               hits=(((1+(pred*actual).sum(-1).sign().numpy())/2*visible).sum(1)).tolist(),
                               energy=actual.square().sum((1,2)).tolist(),error=(actual-pred).square().sum((1,2)).tolist())
    stem='control-alias-matched' if match else 'control-alias'
    (HERE/f'{stem}-{offset}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,offset,[(k,np.mean(r['physical']),sum(r['visible'])) for k,r in out['groups'].items()],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],int(sys.argv[2]),'--matched' in sys.argv[3:])
