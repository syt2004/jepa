"""From-scratch regular-trajectory experiments with real held-action physical outcomes."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE, ROOT, SEEDS
from protected_pixels import images,resize,SIGReg
from spatial_reference import make_spatial
from shared_goal_gradient import route
from witness_switch import pair_metrics
from data import read


def prepare(task):
    if task=='tworooms':
        rgb,labels,units='motion-rgb-new-tworooms','segment-validation-branches-tworooms',HERE/'segment-validation-source-tworooms.npz'
    elif task=='reacher':
        rgb,labels,units='reacher-aligned-fork-rgb','aligned-actions-external-reacher',ROOT/task/'observations.npz'
    elif task=='cube':
        rgb,labels,units='postponed-rgb-cube','choice-branches-cube',HERE/'fresh-cube.npz'
    else:
        raise ValueError(task)
    with np.load(HERE/f'{rgb}.npz') as f,np.load(HERE/f'{labels}.npz') as l:
        np.testing.assert_array_equal(f['ids'],l['ids'])
        test=f['ids']
        pre,goals=[resize(torch.tensor(f[k])) for k in ('pre','end')]
        prefix,options=[torch.tensor(l[k]) for k in ('prefix','branches')]
        dist=l['dist']
    follow=None
    if task=='cube':
        with np.load(HERE/'motion-follow-cube.npz') as f:
            np.testing.assert_array_equal(f['ids'],test)
            follow=torch.tensor(f['action'])
            dist=f['dist']
    with np.load(units) as f:
        mu,sd=f['mean'],f['sd']
    def choose(lengths):
        eligible=np.flatnonzero((lengths>=26)&~np.isin(np.arange(len(lengths)),test))
        return np.random.default_rng(670411).choice(eligible,384,replace=False)
    px,u,_,_,ids,_,_=read(task,episode_selector=choose,episode_limit=640,anchor_frames=True)
    assert len(set(ids))==384 and set(ids).isdisjoint(test)
    z=resize(torch.tensor(px))
    actions=torch.tensor((u-mu)/sd,dtype=torch.float32).reshape(len(z),5,-1)
    return z,actions,ids,test,(pre,goals,prefix,options,dist,follow)


@torch.no_grad()
def score(model,bank,correction=None,writer=False,reader=False,reader_history=3,reader_slots=None,provenance=False):
    model.eval()
    pre,goals,prefix,options,dist,follow=bank
    n,k=dist.shape[:2]
    def encode(px):
        return torch.cat([model.encode({'pixels':images(v)})['emb'] for v in px.split(12)])
    h=encode(pre)
    target=encode(goals)
    head=model.pred_proj.net[-1]
    def switch(enable):
        if correction is not None:
            dw,db=correction
            head.weight.copy_(original_w+dw if enable else original_w)
            head.bias.copy_(original_b+db if enable else original_b)
    original_w,original_b=head.weight.clone(),head.bias.clone()
    cmd=torch.cat((prefix.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
    act=model.action_encoder(cmd)
    def read(x, middle_observed):
        flags=[True,True,middle_observed]
        def predict(states, actions):
            args=(states[:,-reader_history:],actions[:,-reader_history:])
            return (model.predict(*args,observed=flags[-reader_history:]) if provenance else model.predict(*args))[:,-1]
        history=x.repeat_interleave(k,0)
        q=predict(history,act)
        if follow is not None:
            history=torch.cat((history[:,1:],q[:,None]),1)
            next_ac=torch.cat((cmd[:,1:],follow.repeat_interleave(k,0)),1)
            flags=flags[1:]+[False]
            q=predict(history,model.action_encoder(next_ac))
        return q.reshape_as(target)
    switch(writer)
    p=model.predict(h[:,:2],model.action_encoder(prefix))[:,-1]
    switch(reader)
    if reader_slots is not None:
        pos=model.predictor.pos_embedding
        old_pos=pos.clone()
        pos[:,:len(reader_slots)].copy_(old_pos[:,list(reader_slots)])
    pred=read(torch.cat((h[:,:2],p[:,None]),1),False)
    def measure(v):
        cost=(v[:,:,None].double()-target[:,None].double()).square().mean(-1).numpy()
        return pair_metrics(cost,dist)
    scores={k:measure(v) for k,v in [('rollout',pred),('shuffle',pred.roll(1,1)),('observed',read(h,True)),('images',target)]}
    if provenance:
        scores['suppress_observed']=measure(read(h,False))
    scores['middle_mse']=(p-h[:,-1]).square().mean(-1).tolist()
    switch(False)
    if reader_slots is not None:
        pos.copy_(old_pos)
    return scores


def position_input(module,args):
    x,actions=args
    table=module.pos_embedding[0]
    index=torch.arange(x.size(1),device=x.device)
    if module.offset is None:
        return x-table[index],actions
    shifted=(module.offset[:,None]+index)%len(table)
    return x+(table[shifted]-table[index]),actions


def substitution_effect(model,history,action,middle,observed):
    # Freeze the states to exclude a gradient shortcut through the encoder.
    def future(state):
        return model.predict(torch.cat((history,state[:,None]),1),action)[:,-1]
    return future(observed)-future(middle)


def run(task,witness=False,post=False,calibration=False,roles=False,slots=False,position=False,effects=False,feedback=False,rival=False):
    z,u,ids,test,bank=prepare(task)
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+1301)
        batches=[(torch.randperm(len(z),generator=gen)[:16],torch.randint(3,(16,1),generator=gen)+torch.arange(4))
                 for _ in range(256)]
        modes=('cone','cone_reverse','cone_scale') if witness else ('ordinary','equal','stop','scale','foreign')
        if post:
            modes=('post_cone','post_reverse','post_null')
        if calibration or roles or slots:
            modes=('ordinary',)
        if position:
            modes=('effect','shuffled_effect') if effects else ('shift','no_position')
        if feedback:
            from feedback_credit import conditional_loss,pixel_correction,raw_maps
            mapping=raw_maps(z,u,seed,calibrate=feedback in ('calibrated','residual'))
            modes=(feedback,) if feedback in ('calibrated','residual') else ('feedback','reverse','wrong')
        if rival:
            from rival_interval import training
            modes=('calibrated','foreign_width') if rival=='calibrated' else ('local_interval','local_point','local_wrong') if rival=='local' else ('interval','point','wrong','double')
        for mode in modes:
            torch.manual_seed(seed)
            model=make_spatial(u.shape[-1])
            if position:
                hook=model.predictor.register_forward_pre_hook(position_input)
                model.predictor.offset=None
                offset_gen=torch.Generator().manual_seed(seed+6094)
            reg=SIGReg(num_proj=128)
            opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            audits=[]
            for j,(ix,t) in enumerate(batches):
                if feedback and j%32==0:
                    shift=pixel_correction(model,z,mapping,u=u if mode=='residual' else None)
                model.train()
                if position and mode!='no_position':
                    model.predictor.offset=torch.randint(3,(len(ix),),generator=offset_gen)
                emb=model.encode({'pixels':images(z[ix[:,None],t])})['emb']
                ac=model.action_encoder(u[ix[:,None],t[:,:3]])
                teacher=model.predict(emb[:,:3],ac)
                torch.manual_seed(seed*1103+j)
                base=(teacher-emb[:,1:]).square().mean()+.09*reg(emb.transpose(0,1))
                model.pred_proj.eval()
                mid=model.predict(emb[:,:2],ac[:,:2])[:,-1]
                q=model.predict(torch.cat((emb[:,:2],mid[:,None]),1),ac)[:,-1]
                loss=(q-emb[:,3]).square().mean()
                if rival:
                    extra=loss if mode=='double' else training(model,emb[:,:2],ac,mid,emb[:,2],emb[:,3],q,mode)
                elif feedback:
                    loss=conditional_loss(model,emb,ac,mid,q,shift[ix,t[:,0]],mode)
                    extra=0
                elif post:
                    from realized_credit import correct,witnesses
                    from episodic_displacement import hidden
                    normal,sign=witnesses(model,emb[:,:2],ac,mid,emb[:,2],emb[:,3])
                    extra=0
                else:
                    extra=0 if mode=='ordinary' or position else route(model,emb[:,:2],ac,mid,emb[:,3],loss,mode,observed=emb[:,2])
                if effects:
                    inputs=(emb[:,:2].detach(),ac.detach(),mid.detach(),emb[:,2].detach())
                    first=substitution_effect(model,*inputs)
                    previous=model.predictor.offset
                    model.predictor.offset=(previous+1)%3
                    second=substitution_effect(model,*inputs)
                    model.predictor.offset=previous
                    if mode=='shuffled_effect':
                        second=second.roll(1,0)
                    extra=(first-second).square().mean()
                opt.zero_grad()
                (base+loss+extra).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if post:
                    # Freeze the old reading rule in this audit. Re-encode the
                    # full writer after Adam, including its updated image and action encoders.
                    with torch.no_grad():
                        updated=model.encode({'pixels':images(z[ix[:,None],t[:,:2]])})['emb']
                        new_ac=model.action_encoder(u[ix[:,None],t[:,:2]])
                        key=hidden(model,updated,new_ac)[:,-1]
                        head=model.pred_proj.net[-1]
                        moved=updated[:,-1]+head(key)-mid
                        w,b=head.weight.clone(),head.bias.clone()
                        before,after,size=correct(head,key,moved,normal,sign,mode)
                        if mode=='post_null':
                            # Keep the same parameter correction norm and replace
                            # its state coordinates by a fixed cyclic permutation.
                            head.weight.copy_(w+(head.weight-w).roll(1,0))
                            head.bias.copy_(b+(head.bias-b).roll(1,0))
                        audits.append([before,after,size])
            if position and mode!='no_position':
                hook.remove()
            out=dict(train=ids.tolist(),test=test.tolist(),seed=seed,mode=mode,steps=len(batches),scores=score(model,bank))
            if rival:
                (HERE/f'rival-interval-pixels-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
                print(task,seed,mode,flush=True)
                continue
            if feedback:
                (HERE/f'feedback-pixels-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
                print(task,seed,mode,flush=True)
                continue
            if position:
                from shared_state_calibration import probe
                out['calibration']=probe(model,z,u,bank,seed)
                (HERE/f'shared-state-position-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
                print(task,seed,mode,flush=True)
                continue
            if roles:
                from shared_state_roles import check
                out['roles']=check(model,z,u,bank,seed)
                (HERE/f'shared-state-roles-{task}-{seed}.json').write_text(json.dumps(out,allow_nan=False))
                print(task,seed,'roles',flush=True)
                continue
            if calibration or slots:
                from shared_state_calibration import probe
                out['calibration']=probe(model,z,u,bank,seed,slots=slots)
                label='slot' if slots else 'calibration'
                (HERE/f'shared-state-{label}-{task}-{seed}.json').write_text(json.dumps(out,allow_nan=False))
                print(task,seed,'calibration',flush=True)
                continue
            if audits:
                out['projection']=audits
            (HERE/f'shared-goal-pixels-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
            print(task,seed,mode,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--witness' in sys.argv[2:],'--post' in sys.argv[2:],'--calibrate' in sys.argv[2:],'--roles' in sys.argv[2:],'--slots' in sys.argv[2:],'--position' in sys.argv[2:] or '--effects' in sys.argv[2:],'--effects' in sys.argv[2:],'residual' if '--residual-feedback' in sys.argv[2:] else 'calibrated' if '--calibrated-feedback' in sys.argv[2:] else '--feedback' in sys.argv[2:],'calibrated' if '--calibrated-rival' in sys.argv[2:] else 'local' if '--local-rival' in sys.argv[2:] else '--rival' in sys.argv[2:])
