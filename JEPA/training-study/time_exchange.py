"""Fit a LeWM head on ordinary four-frame clips and test physical action choices."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from protected_response import physical, predict
from witness_switch import pair_metrics


def run(task,history=False,routing=False,witness=False,post=False,position=False,feedback=False,rival=False):
    sets=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    states,actions=(torch.cat([item[j] for item in sets]) for j in (0,1))
    ids=np.concatenate([item[2] for item in sets])
    assert len(set(ids))==len(ids)
    model=model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
    layer=model.pred_proj.net[-1]
    original={k:v.clone() for k,v in layer.state_dict().items()}
    enc=model.action_encoder(actions).detach()
    origins,pre,prefix,branches,mid,follow,goal,dist=physical(task,set(ids))
    n,k,d=mid.shape
    past=pre.repeat_interleave(k,0)
    first=torch.cat((prefix.repeat_interleave(k,0),branches.reshape(n*k,1,-1)),1)
    later=torch.cat((first[:,1:],follow.repeat_interleave(k,0)),1)

    @torch.no_grad()
    def evaluate():
        middle=predict(model,past,first)
        def read(v):
            return predict(model,torch.cat((past[:,1:],v.reshape(-1,1,d)),1),later).reshape_as(goal)
        q=read(middle)
        teacher=read(mid)
        costs=(q.double()[:,:,None]-goal.double()[:,None]).square().mean(-1)
        scores=pair_metrics(costs.numpy(),dist)
        scores['mse']=(q-goal).square().mean((1,2)).tolist()
        scores['propagation']=(q-teacher).square().mean((1,2)).tolist()
        return scores

    out=dict(train=ids.tolist(),test=origins,native=evaluate(),seeds={})
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        batches=[(torch.randperm(len(ids),generator=gen)[:16],
                  torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(48)]
        arms={}
        modes=(('two','history_foot','history_future','history_common','history_foreign','history_consensus')
               if history else ('two','center','direct','exchange','permute'))
        if routing:
            modes=('two','route_equal','route_stop','route_scale','route_foreign')
        if witness:
            modes=('route_cone','route_cone_reverse','route_cone_scale')
        if post:
            modes=('post_cone','post_reverse','post_scale')
        if position:
            from shared_goal_pixels import position_input,substitution_effect
            modes=('shift','effect','shuffled_effect')
        if feedback:
            from feedback_credit import conditional_loss,correction,features,fold_maps,model_errors,windows
            sz,su=windows(states,actions)
            mapping=fold_maps(*features(sz,su),seed,calibrate=feedback in ('calibrated','residual'))
            if feedback=='residual':
                layer.load_state_dict(original)
                value=model_errors(model,states,actions,1)
            else:
                value=(sz[:,:,2]-sz[:,:,1]).flatten(0,1)
            shift=correction(mapping,value,model_residual=feedback=='residual').reshape(len(states),3,-1)
            modes=(feedback,) if feedback in ('calibrated','residual') else ('feedback','reverse','wrong')
        if rival:
            from rival_interval import training
            modes={'matched':('matched_interval','matched_wrong'),'calibrated':('calibrated','foreign_width'),
                   'local':('local_interval','local_point','local_wrong')}.get(rival,('interval','point','wrong','double'))
        for mode in modes:
            layer.load_state_dict(original)
            if position:
                hook=model.predictor.register_forward_pre_hook(position_input)
                posgen=torch.Generator().manual_seed(seed+6094)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            stats=[]
            for ix,t in batches:
                z=states[ix[:,None],t]
                a=enc[ix[:,None],t[:,:3]]
                if position:
                    model.predictor.offset=torch.randint(3,(len(ix),),generator=posgen)
                p=model.predict(z[:,:3],a)
                def read(v):
                    return model.predict(torch.cat((z[:,:2],v[:,None]),1),a)[:,-1]
                middle=p[:,1]
                qr=read(middle)
                end_loss=(qr-z[:,3]).square().mean()
                loss=(p-z[:,1:]).square().mean()+end_loss
                if rival:
                    extra=end_loss if mode=='double' else training(model,z[:,:2],a,middle,z[:,2],z[:,3],qr,mode.removeprefix('matched_'))
                    if rival=='matched':
                        g=torch.autograd.grad(extra,qr,retain_graph=True)[0].detach()
                        norm=(2*(qr-z[:,3]).detach()/qr.numel()).norm()
                        extra=extra*(norm/g.norm().clamp_min(1e-15)).detach()
                    loss=loss+extra
                elif feedback:
                    loss=(p-z[:,1:]).square().mean()+conditional_loss(model,z,a,middle,qr,shift[ix,t[:,0]],mode)
                elif position:
                    if mode!='shift':
                        parts=(z[:,:2],a,middle.detach(),z[:,2])
                        effect=substitution_effect(model,*parts)
                        model.predictor.offset=(model.predictor.offset+1)%3
                        other=substitution_effect(model,*parts)
                        if mode=='shuffled_effect':
                            other=other.roll(1,0)
                        loss=loss+(effect-other).square().mean()
                elif mode.startswith('post_'):
                    from realized_credit import witnesses,correct
                    from episodic_displacement import hidden
                    normal,sign=witnesses(model,z[:,:2],a,middle,z[:,2],z[:,3])
                    feat=hidden(model,z[:,:3],a)[:,1].detach()
                    old_w,old_b=layer.weight.detach().clone(),layer.bias.detach().clone()
                elif mode.startswith('route_'):
                    from shared_goal_gradient import route
                    loss=loss+route(model,z[:,:2],a,middle,z[:,3],end_loss,mode[6:],observed=z[:,2])
                elif mode.startswith('history_'):
                    from predictable_motion import history_supervision
                    loss=loss+history_supervision(model,z,a,mode)
                elif mode!='two':
                    if mode=='direct':
                        diff=p[:,1]-p[:,0]
                        target=z[:,2]-z[:,1]
                    elif mode=='center':
                        diff=qr
                        with torch.no_grad():
                            target=read(z[:,2])
                    else:
                        diff=qr-read(p[:,0])
                        with torch.no_grad():
                            target=read(z[:,2])-read(z[:,1])
                        if mode=='permute':
                            target=target.roll(1,0)
                    loss=loss+(diff-target).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if mode.startswith('post_'):
                    with torch.no_grad():
                        dw,db=layer.weight-old_w,layer.bias-old_b
                        delta=feat@dw.T+db
                        before,after,size=correct(layer,feat,delta,normal,sign,mode)
                        ratio=((layer.weight-old_w).square().sum()+(layer.bias-old_b).square().sum()).sqrt()/(dw.square().sum()+db.square().sum()).sqrt().clamp_min(1e-20)
                        if mode=='post_scale':
                            layer.weight.copy_(old_w+ratio*dw)
                            layer.bias.copy_(old_b+ratio*db)
                        stats.append([before,after,size,float(ratio)])
            if position:
                hook.remove()
            arms[mode]=evaluate()
            if stats:
                arms[mode]['projection']=stats
        out['seeds'][str(seed)]=arms
    if rival:
        label='interval' if rival is True else rival
        stem=f'rival-{label}-head'
    elif feedback:
        stem='feedback-head' if feedback is True else f'feedback-{feedback}-head'
    else:
        stem=next((name for enabled,name in ((position,'shared-state-position-head'),(post,'shared-goal-post-head'),
                  (witness,'shared-goal-cone-head'),(routing,'shared-goal-head'),(history,'history-chord-head')) if enabled),'time-exchange')
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in (t for t in sys.argv[1:] if not t.startswith('--')):
        run(task,'--history' in sys.argv[1:],'--route' in sys.argv[1:],'--witness' in sys.argv[1:],'--post' in sys.argv[1:],'--position' in sys.argv[1:],'residual' if '--residual-feedback' in sys.argv[1:] else 'calibrated' if '--calibrated' in sys.argv[1:] else '--feedback' in sys.argv[1:],'matched' if '--matched-rival' in sys.argv[1:] else 'calibrated' if '--calibrated-rival' in sys.argv[1:] else 'local' if '--local-rival' in sys.argv[1:] else '--rival' in sys.argv[1:])
