"""Does removing an episode's arbitrary origin improve the task signal available to a LeWM update?"""
import json
import sys
import numpy as np
import torch

from equal_loss_geometry import logged_states
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, SEEDS, model_for
from patch_origin_choices import Retile,VIEWS
from trace_offset import test_sets
from action_plane_summary import summarize
from witness_switch import pair_metrics
from transition_plans import plans


def centered(x,groups):
    sums=x.new_zeros((int(groups.max())+1,x.shape[-1]))
    sums.index_add_(0,groups,x)
    means=sums/groups.bincount(minlength=len(sums))[:,None].clamp_min(1)
    return x-means[groups]


def rows(z,s,idx):
    episode,t=torch.isfinite(s[idx]).all(-1).nonzero().T
    return z[idx[episode],t].double(),s[idx[episode],t],episode


def readouts(z,s,fit,cal,seed):
    x,y,group=rows(z,s,fit)
    mean,sd=y.mean(0),y.std(0).clamp_min(1e-5)
    y=(y-mean)/sd
    xv,yv,gv=rows(z,s,cal)
    xv=centered(xv,gv)
    yv=centered((yv-mean)/sd,gv)
    gen=torch.Generator().manual_seed(seed+846)
    shuffled=group[torch.randperm(len(group),generator=gen)]
    result={}
    for name,g in [('absolute',torch.zeros_like(group)),('within',group),('shuffled_groups',shuffled)]:
        xx,yy=centered(x,g),centered(y,g)
        gram=xx.T@xx
        eye=torch.eye(xx.shape[1],dtype=xx.dtype)
        ridge=gram.trace()/len(eye)
        options=[]
        for alpha in (.001,.01,.1,1.,10.):
            w=torch.linalg.solve(gram+alpha*ridge*eye,xx.T@yy)
            options.append((float((xv@w-yv).square().mean()),alpha,w))
        best,alpha,w=min(options,key=lambda v:v[0])
        result[name]=(w,alpha,best)
    return result


def twelve_panel(task,m):
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        frames=np.concatenate((f['h'],f['goal']),1)
        flat=frames.reshape(-1,*frames.shape[2:])
        tile=Retile(m)
        z=torch.cat([tile.encode(flat[t:t+12],*VIEWS['native']) for t in range(0,len(flat),12)]).reshape(len(frames),frames.shape[1],-1)
        return (f['ids'].tolist(),z[:,:2],torch.from_numpy(f['pre']),torch.from_numpy(f['u'])[None].expand(len(frames),-1,-1),z[:,2:],f['physical'])


@torch.no_grad()
def long_panel(m,task):
    pack,idx,groups,actions=plans(task)
    n,k=actions.shape[:2]
    raw=torch.as_tensor((actions-pack['mean'])/pack['sd'],dtype=torch.float32).reshape(n*k,5,-1)
    start=torch.from_numpy(pack['start'][idx]).reshape(n,1,-1).repeat_interleave(k,0)
    goals=torch.from_numpy(pack['goal'][idx]).reshape(n,1,-1)
    end=[]
    for x,u in zip(start.split(48),raw.split(48)):
        a=m.action_encoder(u)
        for t in range(5):
            x=torch.cat((x,m.predict(x[:,-3:],a[:,max(0,t-2):t+1])[:,-1:]),1)
        end.append(x[:,-1])
    gold=json.loads((HERE/f'transition-physics-{task}.json').read_bytes())
    assert gold['groups']==groups
    return groups,torch.cat(end).reshape(n,k,-1),goals,np.array(gold['success'])


@torch.no_grad()
def run(task):
    ids,z,u=training_data(task,set())
    s=logged_states(task)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    sets=test_sets(task,set(ids))
    sets['twelve']=twelve_panel(task,m)
    assert not set(sets['twelve'][0])&set(sets['natural'][0])
    ranks={}
    for tag,(g,h,a,cmd,y,d) in sets.items():
        assert not set(ids)&set(g)
        ranks[tag]=(rollout(m,h,a,cmd),y,d)
    long_ids,long_p,long_y,success=long_panel(m,task)
    assert not set(ids)&set(long_ids)
    out={'ids':{tag:q[0] for tag,q in sets.items()},'long_ids':long_ids,'seed':{}}
    hit={}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,cal,hold=order[:72],order[72:92],order[92:]
        maps=readouts(z,s,fit,cal,seed)
        row={'fit':ids[fit].tolist(),'cal':ids[cal].tolist(),'hold':ids[hold].tolist(),'arms':{}}
        for name,(w,alpha,best) in {**maps,'native':(torch.eye(z.shape[-1],dtype=torch.double),0,None)}.items():
            info={'ridge':alpha,'cal_error':best}
            if name!='native':
                x,y,g=rows(z,s,hold)
                _,train_y,_=rows(z,s,fit)
                target=centered(y/train_y.std(0).clamp_min(1e-5),g)
                info['held_motion_mse']=float((centered(x,g)@w-target).square().mean())
            for tag,(p,y,d) in ranks.items():
                for role,q in [('rollout',p),('real',y)]:
                    delta=(q.double()@w)[:,:,None]-(y.double()@w)[:,None]
                    scores=pair_metrics(delta.square().mean(-1).numpy(),d)
                    hit.setdefault(tag+'_'+role,{}).setdefault(name,[]).append(scores)
            distance=((long_p.double()-long_y.double())@w).square().mean(-1).numpy()
            # Identical or exactly tied plans get equal mass.
            mask=distance==distance.min(1,keepdims=True)
            win=(mask*success).sum(1)/mask.sum(1)
            info['five_step_success']=win.tolist()
            hit.setdefault('five_step',{}).setdefault(name,[]).append({'correct':win.tolist(),'trials':[1]*len(win)})
            row['arms'][name]=info
        out['seed'][str(seed)]=row
    out['scores']={tag:{ref:summarize(v,ref)['within'] for ref in v if ref!='within'} for tag,v in hit.items()}
    (HERE/f'within-episode-state-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['scores']['natural_rollout'],out['scores']['twelve_rollout'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
