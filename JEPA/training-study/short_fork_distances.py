"""Read true physical distances at each recorded time of the existing PushT fork panel."""
import numpy as np
import sys
from method_pilot import HERE
from data import read
from task_units import error_units


def extract():
    with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
        ids=f['ids'][64:]
        end=f['dist'][64:]
        groups=f['groups'][64:]
    flat=ids.flatten()
    _,_,_,_,actual,_,state=read('pusht',episode_selector=lambda _:flat,from_reset=True,
                                 anchor_frames=True,pixel_offsets=[0])
    np.testing.assert_array_equal(actual,flat)
    data=state['state'][2*len(flat):8*len(flat),:5].reshape(len(ids),6,6,5)
    np.testing.assert_array_equal(data[:,:,0],np.broadcast_to(data[:,:1,0],data[:,:,0].shape))
    dist=np.stack([error_units('pusht',q[:,:,None],q[:,None],local=True)
                   for q in data.transpose(2,0,1,3)])
    np.testing.assert_allclose(dist[-1],end,rtol=1e-6,atol=1e-7)
    np.savez_compressed(HERE/'short-fork-distances.npz',dist=dist,groups=groups,ids=ids)
    print(len(ids),'held poses with six physical timestamps',flush=True)


def native_check(joint=False):
    import json
    import torch
    from choice_pixels import images
    from method_pilot import model_for
    from protected_response import predict
    from witness_switch import pair_metrics

    torch.set_num_threads(4)
    m=model_for('pusht',2).requires_grad_(False).eval()
    with np.load(HERE/'short-fork-distances.npz') as f:
        groups,dist=f['groups'],f['dist']
    with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
        np.testing.assert_array_equal(groups,f['groups'][64:])
        frames=torch.from_numpy(f['frames'][64:])
        all_a=torch.from_numpy(f['actions'][64:])
    def encode(raw):
        return torch.cat([m.encode({'pixels':images(q[:,None])})['emb'][:,0] for q in raw.split(8)])
    n,k=frames.shape[:2]
    with torch.no_grad():
        history=encode(frames[:,0,0]).repeat_interleave(k,0)[:,None]
        actions=all_a.flatten(0,1)
        out={}
        for t in range(1,6):
            p=predict(m,history[:,-3:],actions[:,max(0,t-3):t])
            history=torch.cat((history,p[:,None]),1)
            z=encode(frames[:,:,t].flatten(0,1)).reshape(n,k,-1)
            if joint:
                from joint_goal_oracle import measure
                row=measure(p.reshape_as(z).double(),z.double(),dist[t])
                out[str(t)]=row
                print(t,'joint horizon',flush=True)
                continue
            row={}
            for key,v in [('rollout',p.reshape_as(z)),('shuffle',p.reshape_as(z).roll(1,1)),('images',z)]:
                cost=(v.double()[:,:,None]-z.double()[:,None]).square().mean(-1).numpy()
                row[key]=pair_metrics(cost,dist[t])
            out[str(t)]=row
            print(t,'native horizon',flush=True)
    name='joint-goal-horizons.json' if joint else 'short-fork-native.json'
    (HERE/name).write_text(json.dumps({'groups':groups.tolist(),'horizons':out},allow_nan=False),encoding='utf8')


if __name__=='__main__':
    native_check('--joint' in sys.argv) if any(a in sys.argv for a in ('--native','--joint')) else extract()
