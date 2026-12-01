"""Compare the exact same twelve physical outcomes before and after the cached 64-pixel path."""
import json
import sys
import numpy as np
import torch

from action_frame_coordinates import run as replay
from action_plane_summary import summarize
from equal_loss_geometry import logged_states
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,SEEDS,model_for
from within_episode_state import readouts,twelve_panel
from witness_switch import pair_metrics


def native_bank(task):
    path=HERE/f'native-twelve-{task}.npz'
    if not path.exists():
        def commands(base,info,model):
            return np.stack([(base+base[:,::-1])/2+s*(base-base[:,::-1])/2 for s in (-1.,1.)],axis=1).astype(base.dtype)
        ids,donor,h,a,cmd,y,state,d=replay(task,repeat=True,plane_experiment=True,order_experiment=True,donor_offset=12,action_transform=commands)
        with np.load(HERE/f'tick-pixels-{task}.npz') as old:
            for v,k in [(ids,'ids'),(donor,'donor'),(cmd,'u'),(a,'pre')]:
                np.testing.assert_array_equal(v,old[k])
            np.testing.assert_allclose(d,old['physical'],rtol=1e-6,atol=1e-7)
        np.savez_compressed(path,ids=ids,h=h,pre=a,u=cmd,y=y,state=state,physical=d)
    with np.load(path) as f:
        return f['ids'].tolist(),torch.from_numpy(f['h']),torch.from_numpy(f['pre']),torch.from_numpy(f['u'])[None].expand(len(f['ids']),-1,-1),torch.from_numpy(f['y']),f['physical']


@torch.no_grad()
def run(task):
    ids,z,u=training_data(task,set())
    s=logged_states(task)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    panels=[native_bank(task),twelve_panel(task,m)]
    assert panels[0][0]==panels[1][0] and set(ids).isdisjoint(panels[0][0])
    menus=[(rollout(m,h,a,cmd),y,phys) for _,h,a,cmd,y,phys in panels]
    table={}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        maps=readouts(z,s,order[:72],order[72:92],seed)
        for name,(w,_,_) in {**maps,'native':(torch.eye(z.shape[-1],dtype=torch.double),0,0)}.items():
            for res,(p,y,phys) in zip(('full','small'),menus):
                for role,v in [('rollout',p),('real',y)]:
                    c=((v.double()@w)[:,:,None]-(y.double()@w)[:,None]).square().mean(-1)
                    table.setdefault(role,{}).setdefault(res+'_'+name,[]).append(pair_metrics(c.numpy(),phys))
    out={'ids':panels[0][0],'comparisons':{}}
    for role,t in table.items():
        out['comparisons'][role]={ref:summarize(t,ref) for ref in ('full_native','full_absolute','small_native','small_within')}
    (HERE/f'native-twelve-geometry-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['comparisons']['rollout']['full_native']['full_within'],out['comparisons']['rollout']['small_native']['full_native'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
