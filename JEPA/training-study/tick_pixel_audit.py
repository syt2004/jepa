import argparse
import numpy as np
import torch
from method_pilot import HERE
from protected_pixels import images
from witness_switch import pair_metrics


def extract(task):
    from action_frame_coordinates import run
    ids,donor,h,pre,u,goals,_,physical=run(task,repeat=True,plane_experiment=True,order_experiment=True,donor_offset=12,order_pixels=True)
    np.savez_compressed(HERE/f'tick-pixels-{task}.npz',ids=ids,donor=donor,h=h.numpy(),pre=pre.numpy(),u=u.numpy(),
                        goal=goals.numpy(),physical=physical)


@torch.no_grad()
def score_model(model,task,exclude):
    with np.load(HERE/f'tick-pixels-{task}.npz') as data:
        ix=~np.isin(data['ids'],exclude)
        h,pre,goals=[torch.from_numpy(data[key][ix]) for key in ('h','pre','goal')]
        u,phys,ids=torch.from_numpy(data['u']),data['physical'][ix],data['ids'][ix]
    model.eval()
    n,k=goals.shape[:2]
    assert n>0 and k==12
    def encode(frames):
        return torch.cat([model.encode({'pixels':images(q)})['emb'] for q in frames.split(8)])
    h=encode(h)
    y=encode(goals)
    mid=model.predict(h,model.action_encoder(pre))[:,-1:]
    ctx=torch.cat((h,mid),1).repeat_interleave(k,0)
    ac=torch.cat((pre.repeat_interleave(k,0),u.repeat(n,1)[:,None]),1)
    p=model.predict(ctx,model.action_encoder(ac))[:,-1].reshape_as(y).double()
    if getattr(model.action_encoder,'mode',None) in ('sum','symmetric'):
        # On these exact reverse pairs both architectures are invariant in real
        # arithmetic. Tie them explicitly before scoring finite-precision costs.
        torch.testing.assert_close(p[:,::2],p[:,1::2],atol=1e-5,rtol=1e-5)
        p=p.reshape(n,6,2,-1).mean(2,keepdim=True).expand(-1,-1,2,-1).reshape_as(p)
    actual=y[:,1::2].double()-y[:,::2].double()
    pred=p[:,1::2]-p[:,::2]
    visible=phys[:,np.arange(0,12,2),np.arange(1,12,2)]>.01
    cost=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
    # Assign the two forecasts to their own two images; independent physical
    # size threshold screens pairs for which reversed execution actually moved the task.
    dots=(pred*actual).sum(-1).numpy()
    return {'ids':ids.tolist(),'physical':pair_metrics(cost,phys),
            'assignment':{'correct':(((1+np.sign(dots))*.5)*visible).sum(1).tolist(),'trials':visible.sum(1).tolist()},
            'energy':actual.square().sum((1,2)).tolist(),'error':(pred-actual).square().sum((1,2)).tolist()}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task')
    torch.set_num_threads(1)
    extract(p.parse_args().task)
