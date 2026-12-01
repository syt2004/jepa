"""Measure the physical and latent responses to reversing one five-command block."""
import sys
import json
import numpy as np
import torch
from action_frame_coordinates import run as simulate
from method_pilot import HERE,model_for


def rows(v):
    v=v.double()
    whole=v[:,:,4]-v[:,:,0]
    half=2*(v[:,:,3]-v[:,:,1])
    energy=whole.square().sum((1,2))
    return {'energy':energy.tolist(),'error':(whole-half).square().sum((1,2)).tolist(),
            'even_error':((v[:,:,4]+v[:,:,0])/2-v[:,:,2]).square().sum((1,2)).tolist(),
            'origin_energy':(v-v.mean((1,2),keepdim=True)).square().mean((1,2)).sum(-1).tolist()}


@torch.no_grad()
def run(task,offset=0):
    ids,donor,h,pre,u,y,state,dist=simulate(task,repeat=True,plane_experiment=True,order_experiment=True,donor_offset=offset)
    n,k=y.shape[:2]
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    mid=m.predict(h,m.action_encoder(pre))[:,-1:]
    ctx=torch.cat((h,mid),1).repeat_interleave(k,0)
    ac=torch.cat((pre.repeat_interleave(k,0),u.repeat(n,1)[:,None]),1)
    p=m.predict(ctx,m.action_encoder(ac))[:,-1].reshape(n,6,5,-1).double()
    y=y.reshape_as(p).double()
    s=state.reshape(n,6,5,-1).astype(float)
    if task in ('reacher','pusht'):
        sl=slice(None) if task=='reacher' else slice(4,5)
        turns=s[:,:,:,sl]-s[:,:,2:3,sl]
        s[:,:,:,sl]=np.arctan2(np.sin(turns),np.cos(turns))
    if task=='pusht':
        s[:,:,:,:4]/=20
        s[:,:,:,4]/=np.pi/9
    actual=y[:,:,4]-y[:,:,0]
    pred=p[:,:,4]-p[:,:,0]
    inner=(actual*pred).sum(-1)
    def record(q):
        return q.sum((1,2)).tolist()
    out={'ids':ids,'donors':[int(x) for x in donor],'physics':rows(torch.from_numpy(s)),'encoding':rows(y),'forecast':rows(p),
         'response_error':record((actual-pred).square()),'dot':inner.sum(1).tolist(),
         'movement':np.stack([dist[:,i*5,i*5+4] for i in range(6)],1).tolist(),
         'individual_dot':inner.tolist(),'physical_unit':{'reacher':'angle','pusht':'task-scaled','cube':'position','tworooms':'position'}[task]}
    full_err=p[:,:,4]-y[:,:,4]
    virtual=(p[:,:,4]+p[:,:,0])/2+p[:,:,3]-p[:,:,1]
    out['factual']=record(full_err.square())
    out['virtual']=record((virtual-y[:,:,4]).square())
    out['half_response_error']=record((2*(p[:,:,3]-p[:,:,1])-actual).square())
    name='tick-order-repeat' if offset else 'tick-order'
    (HERE/f'{name}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
