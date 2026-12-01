"""Measure two credit paths for a single past command using a blinded actuator-coordinate repair."""
import json
import math
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from method_pilot import HERE, model_for
from protected_response import physical
from target_shortening_replication import compare
from witness_switch import pair_metrics


def rotation(d, degrees):
    theta = math.radians(degrees)
    q = torch.eye(d)
    for i in range(0,d-1,2):
        q[i:i+2,i:i+2] = torch.tensor([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    return q


def apply_map(block, matrix):
    return (block.reshape(*block.shape[:-1],5,-1) @ matrix).flatten(-2)


def read(m, h, old, act, following, mode):
    # Only the middle command is subject to calibration. Prefix and suffix remain known.
    new = m.action_encoder(act)
    hist = torch.cat((old,new),1)
    mid = m.predict(h,hist)[:,-1:]
    via_state = mid.detach() if mode=='cut_state' else mid
    via_replay = new.detach() if mode=='cut_replay' else new
    nxt = m.predict(torch.cat((h,via_state),1),
                    torch.cat((old,via_replay,following),1))[:,-1]
    return mid[:,0],nxt


def held(m, bank, matrix):
    ids,h,pre,options,mid,follow,y,physical_dist = bank
    n,k = options.shape[:2]
    # Use a two-frame prefix, matching the training window. It contains the two
    # most recent real images and the intervening logged action.
    hist = h[:,1:3].repeat_interleave(k,0)
    old = m.action_encoder(pre[:,-1:]).repeat_interleave(k,0)
    last = m.action_encoder(follow).repeat_interleave(k,0)
    with torch.no_grad():
        p,q=read(m,hist,old,apply_map(options.reshape(n*k,1,-1),matrix),last,'ordinary')
    results={}
    for key,pred,target in [('mid',p.reshape_as(mid),mid),('end',q.reshape_as(y),y)]:
        i,j=torch.triu_indices(k,k,1)
        dp=(pred[:,i]-pred[:,j]).double()
        dy=(target[:,i]-target[:,j]).double()
        # Gate on actual physical distinguishability of the terminal outcomes only
        # for the terminal panel. Middle assignment reports all distinct encoded pairs.
        keep=physical_dist[:,i,j]>.01 if key=='end' else dy.square().sum(-1).numpy()>1e-12
        dots=(dp*dy).sum(-1).numpy()
        results[key]={'mse':(pred-target).double().square().mean((1,2)).tolist(),
                      'assignment':{'correct':(((1+np.sign(dots))*.5)*keep).sum(1).tolist(),
                                    'trials':keep.sum(1).tolist()}}
    cost=(q.reshape_as(y).double()[:,:,None]-y[:,None].double()).square().mean(-1)
    results['physical']=pair_metrics(cost.numpy(),physical_dist)
    return results


def verify_paths(task):
    _,z,u=training_data(task,set())
    z,u=z[:8],u[:8]
    d=u.shape[-1]//5
    m=model_for(task,d).eval().requires_grad_(False)
    ac=m.action_encoder(u)
    gradients,values={},{}
    for mode in ('ordinary','cut_replay','cut_state','one'):
        mat=rotation(d,30).requires_grad_()
        mid,end=read(m,z[:,:2],ac[:,:1],apply_map(u[:,1:2],mat),ac[:,2:3],mode)
        loss=(mid-z[:,2]).square().mean()
        if mode!='one':
            loss=(loss+(end-z[:,3]).square().mean())/2
        values[mode]=(mid.detach(),end.detach())
        gradients[mode]=torch.autograd.grad(loss,mat)[0]
    for val in values.values():
        for actual,ref in zip(val,values['ordinary']):
            torch.testing.assert_close(actual,ref,rtol=0,atol=0)
    delta=gradients['cut_replay']+gradients['cut_state']-gradients['one']/2-gradients['ordinary']
    torch.testing.assert_close(delta,torch.zeros_like(delta),rtol=0,atol=2e-6)
    return float(delta.norm()/gradients['ordinary'].norm().clamp_min(1e-16))


def run(task):
    ids,z,u=training_data(task,set())
    bank=physical(task,set(ids))
    d=u.shape[-1]//5
    m=model_for(task,d).eval().requires_grad_(False)
    seeds=(523,1537,3929,6151,8191,12007)
    identity=torch.eye(d)
    output={'train':ids.tolist(),'test':bank[0],'seeds':seeds,'nsteps':24,'conditions':{}}
    with torch.no_grad():
        ac=m.action_encoder(u)
    for degrees in (30,0):
        q=rotation(d,degrees)
        series={}
        before=held(m,bank,q)
        native=held(m,bank,identity)
        for seed in seeds:
            gen=torch.Generator().manual_seed(seed)
            batches=[(torch.randperm(len(ids),generator=gen)[:16], torch.randint(3,(16,1),generator=gen)+torch.arange(4))
                     for _ in range(24)]
            for mode in ('ordinary','cut_replay','cut_state','one','misassigned'):
                matrix=identity.clone().requires_grad_()
                opt=torch.optim.Adam([matrix],lr=.015)
                for ix,t in batches:
                    v=z[ix[:,None],t]
                    block=u[ix,t[:,1]][:,None]
                    if mode=='misassigned':
                        block=block.roll(1,0)
                    arr=apply_map(block,q@matrix)
                    mid,end=read(m,v[:,:2],ac[ix,t[:,0]][:,None],arr,ac[ix,t[:,2]][:,None],mode)
                    one=(mid-v[:,2]).square().mean()
                    loss=one if mode=='one' else .5*(one+(end-v[:,3]).square().mean())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                fitted=(q@matrix).detach()
                row=held(m,bank,fitted)
                row['effective_map']=fitted.tolist()
                row['map_error']=float((fitted-identity).norm())
                series.setdefault(mode,[]).append(row)
        series.update(native=[native]*len(seeds),before=[before]*len(seeds))
        metrics={}
        for label,a,b in [('calibration','ordinary','misassigned'),('recovery','ordinary','before'),
                          ('candidate','cut_replay','ordinary'),('reverse_control','cut_replay','cut_state'),
                          ('one_step_control','cut_replay','one'),('planted_gap','native','before')]:
            metrics[label]={}
            for key in ('physical','mid','end'):
                def select(arm):
                    return [v[key] if key=='physical' else v[key]['assignment'] for v in series[arm]]
                metrics[label][key]=compare({'protected':select(a),'reference':select(b)},'reference')
        output['conditions'][degrees]={'rows':series,'metrics':metrics}
        print(task,degrees,[(k,round(v['end']['pp'],2)) for k,v in metrics.items()],flush=True)
    (HERE/f'action-calibration-paths-{task}.json').write_text(json.dumps(output,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
