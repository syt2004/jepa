"""Use the observed endpoint to supervise the odd part of the last micro-command block."""
import sys
import json
import torch
from method_pilot import HERE,SEEDS
from protected_pixels import images,SIGReg
from shared_goal_pixels import prepare,score
from spatial_reference import make_spatial


def commands(u,mode):
    raw=u.unflatten(-1,(5,-1))
    perm=[2,4,0,3,1] if mode=='permuted' else [4,3,2,1,0]
    other=raw[...,perm,:].flatten(-2)
    return (u,other,.75*u+.25*other,.25*u+.75*other)


def combine(full,reverse,half,other_half,mode):
    if mode=='point':
        return full
    if mode=='half':
        return half
    if mode=='even':
        # Match full odd response; extrapolate the even component from half scale.
        return (half+other_half)/2+(full-reverse)/2
    return (full+reverse)/2+(half-other_half)


def endpoint(model,context,raw,mode):
    options=commands(raw[:,-1:],mode)
    if mode=='point':
        return model.predict(context,model.action_encoder(raw))[:,-1]
    # Only the currently applied five-tick block differs across these four readings.
    menu=torch.cat([torch.cat((raw[:,:-1],last),1) for last in options])
    pred=model.predict(context.repeat(4,1,1),model.action_encoder(menu))[:,-1]
    return combine(*pred.chunk(4),mode)


def run(task,architecture=False,rank_control=False,additive=False,audit_invariants=False):
    frames,actions,ids,test,bank=prepare(task)
    out={'train':ids.tolist(),'test':test.tolist(),'seeds':{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+1301)
        batches=[(torch.randperm(len(frames),generator=gen)[:16],
                  torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(256)]
        out['seeds'][str(seed)]={}
        modes=('ordinary','ordered','scramble','direct','symmetric') if architecture else ('point','odd','permuted','even','half')
        if rank_control:
            modes=('full_rank',)
        if additive:
            modes=('sum',)
        if audit_invariants:
            modes=('sum','symmetric')
        for mode in modes:
            torch.manual_seed(seed)
            if architecture:
                from tick_composition import make
                model=make(actions.shape[-1],mode)
            else:
                model=make_spatial(actions.shape[-1])
            opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j,(ix,t) in enumerate(batches):
                model.train()
                z=model.encode({'pixels':images(frames[ix[:,None],t])})['emb']
                u=actions[ix[:,None],t[:,:3]]
                ac=model.action_encoder(u)
                teacher=model.predict(z[:,:3],ac)
                torch.manual_seed(seed*1103+j)
                loss=(teacher-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                model.pred_proj.eval()
                mid=model.predict(z[:,:2],ac[:,:2])[:,-1:]
                q=endpoint(model,torch.cat((z[:,:2],mid),1),u,'point' if architecture else mode)
                loss=loss+(q-z[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            out['seeds'][str(seed)][mode]=score(model,bank)['rollout']
            if architecture:
                from tick_pixel_audit import score_model
                out.setdefault('audit',{}).setdefault(str(seed),{})[mode]=score_model(model,task,ids)
            print(task,seed,mode,flush=True)
    if audit_invariants:
        for mode,stem in [('sum','tick-sum'),('symmetric','tick-composition')]:
            path=HERE/f'{stem}-{task}.json'
            stored=json.loads(path.read_bytes())
            for s in out['seeds']:
                assert stored['seeds'][s][mode]==out['seeds'][s][mode]
                stored['audit'][s][mode]=out['audit'][s][mode]
            path.write_text(json.dumps(stored,allow_nan=False))
        return
    stem='tick-sum' if additive else 'tick-rank-control' if rank_control else 'tick-composition' if architecture else 'tick-supervision'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],any(arg in sys.argv for arg in ('--architecture','--rank-control','--sum','--audit-invariants')),
        '--rank-control' in sys.argv,'--sum' in sys.argv,'--audit-invariants' in sys.argv)
