"""Train an action-conditioned JEPA with a variance floor on forecastable displacement."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from protected_pixels import images,make_model,resize,SIGReg
from method_pilot import HERE
from witness_switch import pair_metrics

COORDINATE_ARMS = ['coord_'+mode for mode in
                   ('innovation','raw','difference','history_innovation','history_difference')]
INTERACTION_ARMS = ['interaction_'+mode for mode in
                    ('mixed','foreign','causal','causal_foreign','replicated','replicated_foreign',
                     'replicated_prefix','replicated_prefix_foreign')]
PLANE_ARMS = ['plane_'+mode for mode in ('shared','fixed','command','shell','free_radius','flat',
                                         'goal_shell','goal_foreign','goal_free')]
LINE_ARMS = ['line_'+mode for mode in ('quotient','point','scale','foreign','exact','exact_scale','constraints',
                                       'near_exact','near_random','near_constraints','near_exact_scale')]
PAIRED_LINE_ARMS = ['pairedline_'+mode for mode in ('exact','point','constraints','foreign_pair')]
LONG_LINE_ARMS = ['longline_'+mode for mode in ('point','exact','exact_scale','constraints','foreign_pair')]
JOINT_ARMS = ['joint_'+mode for mode in ('point','exact','scale','foreign','pair','full')]
TICK_ARMS = ['tick_'+mode for mode in ('point','odd','permuted','even','half')]
MICRO_ARMS = ['micro_'+mode for mode in ('ordinary','ordered','scramble','direct','symmetric','sum')]

def variation(z,p,mode,axes):
    # (independent poses, two distinct logged branches per pose, D).
    start,goal=z[:,:,0],z[:,:,-1]
    if mode in ('fork','swapped','fork_var'):
        yd=(goal[:,0]-goal[:,1])/2**.5
        pd=(p[:,0]-p[:,1])/2**.5
    elif mode=='different':
        yd=(goal[:,0]-goal[:,1].roll(1,0))/2**.5
        pd=(p[:,0]-p[:,1].roll(1,0))/2**.5
    else:
        yd=(goal-start).flatten(0,1)
        pd=(p-start).flatten(0,1)
    if mode=='swapped':
        pd=pd.roll(1,0)
    truth=yd@axes
    residual=(yd-pd)@axes
    signal=truth.square().mean(0)
    if mode not in ('motion_var','fork_var'):
        signal=signal-residual.square().mean(0)
    # Standard-deviation target 0.5 in the scale of the ordinary SIGReg
    # target. Positive part is outside the batch mean, so bad predictions cost.
    return (.25-signal).clamp_min(0.).mean()


def exchange(model, x, a, z, p, q, mode):
    """Read two alternative middle states with identical history and commands."""
    def other(states):
        return states.reshape(-1,2,states.size(-1)).flip(1).reshape_as(states)

    def read(middle):
        return model.predict(torch.cat((x,middle[:,None]),1),a[:,:2])[:,-1]

    actual=z[:,1].detach()
    with torch.no_grad():
        target=read(actual)-read(other(actual))
    difference=q-read(other(p))
    if mode=='permute':
        target=target.reshape(-1,2,target.size(-1)).roll(1,0).reshape_as(target)
    elif mode=='direct':
        target=actual-other(actual)
        difference=p-other(p)
    return (difference-target).square().mean()


def consecutive(model,z,a,mode):
    # Two real middle frames from one logged trajectory. Read both with
    # identical factual prefix and command. Neither forecast sees its target.
    middles=model.predict(z[:,:2],a[:,:2])
    def read(state):
        return model.predict(torch.cat((z[:,:2],state[:,None]),1),a)[:,-1]
    pred=read(middles[:,1])
    with torch.no_grad():
        actual=read(z[:,2])
    if mode=='time_exchange':
        pred=pred-read(middles[:,0])
        with torch.no_grad():
            actual=actual-read(z[:,1])
    return (pred-actual).square().mean()


def history_supervision(model,z,a,mode):
    from history_chord import labels
    p=model.predict(z[:,:2],a[:,:2])[:,-1]
    def read(v):
        return model.predict(torch.cat((z[:,:2],v[:,None]),1),a)[:,-1]
    with torch.no_grad():
        short=model.predict(z[:,1:2],a[:,1:2])[:,-1]
        d=short-p
        base,shift,_,_=labels(read,p,d,z[:,2],z[:,3])
        if mode in ('history_common','history_consensus','history_foreign'):
            b=p+base[:,None]*d
            mid=(read(b+d)+read(b-d))/2
            residual=z[:,3]-mid
            if mode=='history_foreign':
                residual=residual.roll(2,0)
            # Keep both preceding commands; vary only the one applied after
            # the middle state. Borrow commands from different starting poses.
            controls=torch.cat([torch.cat((a[:,:2],a[:,2:].roll(k,0)),1) for k in (2,4,6)])
            def probes(v):
                hist=torch.cat((z[:,:2],v[:,None]),1).repeat(3,1,1)
                return model.predict(hist,controls)[:,-1].reshape(3,len(v),-1)
            slope=(probes(b+d)-probes(b-d))/2
            gain=(slope*residual[None]).sum(-1)
            shift=(gain.mean(0)/(d.square().sum(-1)+slope.square().sum(-1).mean(0)).clamp_min(1e-12)).clamp(-1,1)
            if mode=='history_consensus':
                shift=shift*((gain.amin(0)*gain.amax(0))>0)
        elif mode=='history_foot':
            shift=torch.zeros_like(shift)
        elif mode=='history_wrong':
            shift=shift.roll(2,0)
        elif mode=='history_reverse':
            shift=-shift
        target=p+(base+shift)[:,None]*d
    return (p-target).square().mean()


@torch.no_grad()
def evaluate(m,raw,u,dist,provenance=False):
    m.eval()
    n,k=raw.shape[:2]
    def encode(frames):
        return torch.cat([m.encode({'pixels':images(v[:,None])})['emb'][:,0] for v in frames.split(64)])
    path=encode(raw[:,0,0]).repeat_interleave(k,0)[:,None]
    a=m.action_encoder(u.flatten(0,1))
    out={}
    for j in range(5):
        start=max(0,j-2)
        args=(path[:,-3:],a[:,start:j+1])
        flags=[i==0 for i in range(start,j+1)]
        p=(m.predict(*args,observed=flags) if provenance else m.predict(*args))[:,-1]
        path=torch.cat((path,p[:,None]),1)
        goal=encode(raw[:,:,j+1].flatten(0,1)).reshape(n,k,-1)
        y=p.reshape_as(goal)
        row={}
        for name,choice in [('rollout',y),('shuffle',y.roll(1,1)),('images',goal)]:
            c=(choice.double()[:,:,None]-goal.double()[:,None]).square().mean(-1).numpy()
            row[name]=pair_metrics(c,dist[j+1])
        true=goal-goal.mean(1,keepdim=True)
        pred=y-y.mean(1,keepdim=True)
        row.update(effect=true.square().mean((1,2)).tolist(),error=(true-pred).square().mean((1,2)).tolist(),
                   forecast=pred.square().mean((1,2)).tolist())
        out[str(j+1)]=row
    return out


def run(seed,modes,steps,source):
    joint_menu=all(mode in JOINT_ARMS for mode in modes)
    if not joint_menu and any(mode in JOINT_ARMS for mode in modes):
        raise ValueError('Use one menu size per run')
    num_poses,num_branches=(4,4) if joint_menu else (8,2)
    with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
        groups=f['groups']
        raw=resize(torch.from_numpy(f['frames']))
        actions=torch.from_numpy(f['actions'])
    with np.load(HERE/'short-fork-distances.npz') as f:
        np.testing.assert_array_equal(f['groups'],groups[64:])
        dist=f['dist']
    assert len(set(groups))==112
    gen=torch.Generator().manual_seed(seed+102)
    batches=[]
    for j in range(steps):
        poses=torch.randperm(64,generator=gen)[:num_poses]
        branches=torch.rand(num_poses,6,generator=gen).argsort(1)[:,:num_branches]
        # A true fork shares its initial state only at reset. Mix segments
        # starting at reset with ordinary factual windows, identically in all arms.
        t=0 if j%2==0 else int(torch.randint(3,(1,),generator=gen))
        batches.append((poses,branches,t))
    for mode in modes:
        torch.manual_seed(seed)
        coordinates=mode.startswith('coord_')
        if mode in MICRO_ARMS:
            from tick_composition import make
            model=make(actions.shape[-1],mode[6:])
        elif coordinates:
            if source != 'spatial':
                raise ValueError('Coordinate pilots use --source spatial.')
            from innovation_coordinates import make
            model=make(actions.shape[-1],mode[6:])
        elif mode.startswith('plane_'):
            if source!='spatial':
                raise ValueError('Plane pilots use --source spatial.')
            from action_plane_predictor import make
            model=make(actions.shape[-1],mode[6:])
        elif source=='spatial':
            from spatial_reference import make_spatial
            model=make_spatial(actions.shape[-1])
        else:
            model=make_model(actions.shape[-1])
        reg=SIGReg(num_proj=128)
        opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
        audits=[]
        if mode.startswith(('interaction_causal','interaction_replicated')):
            from interaction_residual import PastErrors,causal_loss
            memory=PastErrors()
        if mode.startswith('feedback_'):
            from feedback_credit import adjusted_loss,pixel_correction,push_maps
            mapping=push_maps(raw[:64],actions[:64],seed,mode in ('feedback_calibrated','feedback_residual'))
        for j,(poses,branches,t) in enumerate(batches):
            if mode.startswith('feedback_') and j%32==0:
                control=actions[:64].flatten(0,1) if mode=='feedback_residual' else None
                delta=pixel_correction(model,raw[:64].flatten(0,1),mapping,first=0,u=control).reshape(64,6,3,-1)
            model.train()
            bare=raw[poses[:,None],branches,t:t+4].flatten(0,1)
            u=actions[poses[:,None],branches,t:t+3].flatten(0,1)
            z=model.encode({'pixels':images(bare)})['emb']
            a=model.action_encoder(u)
            if mode.startswith('plane_goal_'):
                teacher,alignment=model.supervised_plane(z,a,pair_stride=2)
            else:
                teacher=model.predict(z[:,:3],a)
            torch.manual_seed(seed*1009+j)
            loss=(teacher-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
            model.pred_proj.eval()
            # Closed-loop two-step forecast from a single real image. With a
            # factual pair at reset use the same image for both predictions.
            x=z[:,:1]
            if t==0:
                x=x.reshape(num_poses,num_branches,1,-1)[:,:1].expand(-1,num_branches,-1,-1).reshape(16,1,-1)
            p=model.predict(x,a[:,:1])[:,-1]
            args=(torch.cat((x,p[:,None]),1),a[:,:2])
            q=(model.predict(*args,observed=[True,False]) if coordinates else model.predict(*args))[:,-1]
            end_loss=(q-z[:,2]).square().mean()
            if mode.startswith('line_'):
                from goal_line_quotient import goal_loss,neighbor_loss
                if mode.startswith('line_near_'):
                    end_loss=neighbor_loss(q,z[:,2],x,mode[10:],identical=t==0)
                else:
                    end_loss=goal_loss(p,q,z[:,1],z[:,2],mode[5:],stride=2)
            if mode.startswith('pairedline_'):
                from goal_line_quotient import logged_fork_loss
                end_loss=logged_fork_loss(p,q,z[:,1],z[:,2],mode[11:],t==0)
            if mode in ('interaction_mixed','interaction_foreign'):
                from interaction_residual import endpoint_loss
                end_loss=endpoint_loss(q,z[:,2],p,z[:,1],u[:,1],mode[12:],paired=True)
            if mode.startswith(('interaction_causal','interaction_replicated')):
                end_loss=causal_loss(memory,q,z[:,2],x,u[:,:1],p,z[:,1],u[:,1],poses.repeat_interleave(2),mode[12:])
            loss=loss+end_loss
            if (mode.startswith('tick_') or mode in MICRO_ARMS) and t==0:
                from tick_supervision import endpoint
                controls=actions[poses[:,None],branches,:5].flatten(0,1)
                trajectory=torch.cat((x,p[:,None],q[:,None]),1)
                full=model.action_encoder(controls)
                for step in (2,3):
                    pred=model.predict(trajectory[:,-3:],full[:,step-2:step+1])[:,-1:]
                    trajectory=torch.cat((trajectory,pred),1)
                final=endpoint(model,trajectory[:,-3:],controls[:,-3:],'point' if mode in MICRO_ARMS else mode[5:])
                obs=raw[poses[:,None],branches,5:6].flatten(0,1)
                actual=model.encode({'pixels':images(obs)})['emb'][:,0]
                loss=loss+(final-actual).square().mean()
            if (mode.startswith('longline_') or joint_menu) and t==0:
                from goal_line_quotient import goal_loss
                controls=actions[poses[:,None],branches,:5].flatten(0,1)
                trajectory=torch.cat((x,p[:,None],q[:,None]),1)
                all_actions=model.action_encoder(controls)
                for step in range(2,5):
                    terminal=model.predict(trajectory[:,-3:],all_actions[:,step-2:step+1])[:,-1:]
                    trajectory=torch.cat((trajectory,terminal),1)
                obs=raw[poses[:,None],branches,5:6].flatten(0,1)
                actual=model.encode({'pixels':images(obs)})['emb'][:,0]
                first,second=terminal[:,0].reshape(8,2,-1).unbind(1)
                y1,y2=actual.reshape(8,2,-1).unbind(1)
                criterion=mode[9:]
                if criterion=='foreign_pair':
                    second,y2=second.roll(1,0),y2.roll(1,0)
                    criterion='exact'
                if joint_menu and mode!='joint_pair':
                    from joint_goal_cost import joint_loss
                    loss=loss+joint_loss(terminal.reshape(num_poses,num_branches,-1),
                                         actual.reshape(num_poses,num_branches,-1),mode[6:])
                else:
                    loss=loss+goal_loss(first,second,y1,y2,'exact' if mode=='joint_pair' else criterion)
            if mode.startswith('plane_goal_'):
                loss=loss+end_loss.detach()*alignment
            axes=F.normalize(torch.randn(z.shape[-1],64),dim=0)
            if mode.startswith('rival_'):
                from rival_interval import training
                extra=end_loss if mode=='rival_double' else training(model,x,a[:,:2],p,z[:,1],z[:,2],q,mode[6:])
                loss=loss+extra
            elif mode.startswith('feedback_'):
                middle_shift=delta[poses[:,None],branches,t].flatten(0,1)
                loss=loss-end_loss+adjusted_loss(model,x,z[:,2],a[:,:2],p,q,middle_shift,mode[9:])
            elif mode.startswith('post_'):
                from realized_credit import correct,witnesses
                from episodic_displacement import hidden
                normal,sign=witnesses(model,x,a[:,:2],p,z[:,1],z[:,2])
            elif mode.startswith('route_'):
                from shared_goal_gradient import route
                loss=loss+route(model,x,a[:,:2],p,z[:,2],end_loss,mode[6:],observed=z[:,1])
            elif mode.startswith('history_'):
                loss=loss+history_supervision(model,z,a,mode)
            elif mode in ('time_exchange','time_center'):
                loss=loss+consecutive(model,z,a,mode)
            elif t==0 and not coordinates and not joint_menu and not mode.startswith(('interaction_','plane_','line_','pairedline_','longline_','tick_','micro_')):
                if mode in ('exchange','permute','direct'):
                    loss=loss+exchange(model,x,a,z,p,q,mode)
                else:
                    for h,pred in ((1,p),(2,q)):
                        aux=variation(z[:,:h+1].reshape(8,2,h+1,-1),pred.reshape(8,2,-1),mode,axes)
                        loss=loss+float(mode!='ordinary')*.5*aux
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if mode.startswith('post_'):
                assert source=='spatial'
                with torch.no_grad():
                    updated=model.encode({'pixels':images(bare[:,:1])})['emb']
                    if t==0:
                        updated=updated.reshape(8,2,1,-1)[:,:1].expand(-1,2,-1,-1).reshape(16,1,-1)
                    new_ac=model.action_encoder(u[:,:1])
                    key=hidden(model,updated,new_ac)[:,-1]
                    head=model.pred_proj.net[-1]
                    moved=updated[:,-1]+head(key)-p
                    w,bias=head.weight.clone(),head.bias.clone()
                    checks=correct(head,key,moved,normal,sign,mode)
                    if mode=='post_null':
                        head.weight.copy_(w+(head.weight-w).roll(1,0))
                        head.bias.copy_(bias+(head.bias-bias).roll(1,0))
                    audits.append(checks)
        scores=evaluate(model,raw[64:],actions[64:],dist,provenance=coordinates)
        out=dict(seed=seed,mode=mode,steps=steps,train=groups[:64].tolist(),test=groups[64:].tolist(),results=scores)
        if mode.startswith(('interaction_causal','interaction_replicated')):
            out['audit']=memory.audit
        if audits:
            out['projection']=audits
        if mode in MICRO_ARMS:
            from tick_pixel_audit import score_model
            out['order_audit']=score_model(model,'pusht',groups[:64])
        dest=HERE/f'predictable-motion-{source}-{steps}-{seed}-{mode}.json'
        dest.write_text(json.dumps(out,allow_nan=False),encoding='utf8')
        print(seed,mode,steps,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('modes',nargs='+',choices=['ordinary','temporal','motion_var','different','fork','swapped','fork_var','exchange','permute','direct','time_exchange','time_center','history_future','history_foot','history_wrong','history_reverse','history_common','history_consensus','history_foreign','route_equal','route_stop','route_scale','route_foreign','route_cone','route_cone_reverse','route_cone_scale','post_cone','post_reverse','post_null','feedback_calibrated','feedback_full','feedback_reverse','feedback_wrong','feedback_residual','rival_interval','rival_point','rival_wrong','rival_double','rival_calibrated','rival_foreign_width']+COORDINATE_ARMS+INTERACTION_ARMS+PLANE_ARMS+LINE_ARMS+PAIRED_LINE_ARMS+LONG_LINE_ARMS+JOINT_ARMS+TICK_ARMS+MICRO_ARMS)
    parser.add_argument('--steps',type=int,default=384)
    parser.add_argument('--source',choices=('raw','spatial'),default='raw')
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.seed,args.modes,args.steps,args.source)
