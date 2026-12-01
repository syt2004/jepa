"""Matched predictor training on deployed LeWM encodings; audit geometry on factual forks."""
import json
import sys
import numpy as np
import torch
from torch import nn

from action_plane_predictor import ShellPredictor
from innovation_native_coordinates import make_native
from method_pilot import HERE,ROOT,SEEDS,panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def build(dim,adim,mode):
    base=make_native(dim,adim,'raw')
    m=ShellPredictor(base.encoder,base.predictor,base.action_encoder,base.projector,base.pred_proj)
    m.frame=nn.Linear(48,dim*4)
    nn.init.normal_(m.frame.weight,std=.01)
    nn.init.zeros_(m.frame.bias)
    m.register_buffer('anchor',torch.eye(dim,4))
    m.direction=nn.Linear(48,dim,bias=False)
    m.radius=nn.Linear(48,1)
    nn.init.zeros_(m.radius.weight)
    nn.init.zeros_(m.radius.bias)
    m.plane_mode=mode
    return m


@torch.no_grad()
def evaluate(m,bank):
    ids,h,pre,branches,y,d=bank
    n,k=branches.shape[:2]
    a0=m.action_encoder(pre)
    c,_,t,r,v=m.geometry(h[:,:2],a0)
    plane=(c+t)[:,-1:]
    full=plane+(r*v)[:,-1:]
    commands=torch.cat((pre.repeat_interleave(k,0),branches.flatten(0,1)[:,None]),1)
    ac=m.action_encoder(commands)
    out={'ids':ids}
    for label,mid in [('rollout',full),('flat_writer',plane),('observed',h[:,2:3])]:
        ctx=torch.cat((h[:,:2],mid),1).repeat_interleave(k,0)
        c,axes,t,r,v=(x[:,-1].unflatten(0,(n,k)).double() for x in m.geometry(ctx,ac))
        q=c+t+r*v
        y=y.double()
        def report(pred):
            cost=(pred[:,:,None]-y[:,None]).square().mean(-1).numpy()
            return pair_metrics(cost,d)
        out[label]=report(q)
        if label=='rollout':
            out['flat_reader']=report(c+t)
            out['foreign_angle']=report(c+t+r*v.roll(1,1))
            diff=y-y.mean(1,keepdim=True)
            along=(axes.transpose(-1,-2)@diff[...,None]).squeeze(-1)
            out['goal_energy']=diff.square().sum((1,2)).tolist()
            out['in_plane']=along.square().sum((1,2)).tolist()
            out['radius_energy']=r.square().mean((1,2)).tolist()
    return out


def run(task,supervise=False):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=[torch.cat([p[i] for p in parts]) for i in (0,1)]
    ids=np.concatenate([p[2] for p in parts])
    banks=test_sets(task,set(ids))
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+1301)
        batches=[(torch.randperm(len(z),generator=gen)[:16],torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(128)]
        for mode in (('goal_shell','goal_free','goal_foreign') if supervise else ('shell','free_radius','flat')):
            torch.manual_seed(seed)
            m=build(z.shape[-1],u.shape[-1],mode)
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            for ix,t in batches:
                obs=z[ix[:,None],t]
                ac=m.action_encoder(u[ix[:,None],t[:,:3]])
                if supervise:
                    teacher,alignment=m.supervised_plane(obs,ac)
                else:
                    teacher=m.predict(obs[:,:3],ac)
                mid=teacher[:,1:2]
                end=m.predict(torch.cat((obs[:,:2],mid),1),ac)[:,-1]
                end_loss=(end-obs[:,3]).square().mean()
                loss=(teacher-obs[:,1:]).square().mean()+end_loss
                if supervise:
                    loss=loss+end_loss.detach()*alignment
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            m.eval()
            out=dict(seed=seed,train=ids.tolist(),mode=mode,panels={key:evaluate(m,b) for key,b in banks.items()})
            (HERE/f'action-plane-native-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for t in [s for s in sys.argv[1:] if s!='--goals']:
        run(t,'--goals' in sys.argv)
