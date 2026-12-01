"""Fit task geometry at the visual projector, protecting every clip's native predictive loss to first order."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from equal_loss_geometry import logged_states
from forecast_rotation import training_data,score
from goal_log_odds import rollout
from latent_twist import sigmoid_stat
from method_pilot import HERE,SEEDS,model_for
from module import SIGReg
from trace_offset import test_sets
from action_plane_summary import summarize


def pairs(s,gen):
    e,t=torch.isfinite(s).all(-1).nonzero().T
    i,j=torch.triu_indices(len(e),len(e),1)
    same=e[i]==e[j]
    rows=[]
    for m in (same,~same):
        bank=m.nonzero()[:,0]
        rows.append(bank[torch.randint(len(bank),(512,),generator=gen)])
    sel=torch.cat(rows)
    return e[i[sel]],t[i[sel]],e[j[sel]],t[j[sel]]


def null_gradient(g,guards):
    v=F.normalize(guards.flatten(1).double(),dim=1)
    g=g.flatten().double()
    coeff=torch.linalg.pinv(v@v.T,hermitian=True,rtol=1e-8)@(v@g)
    proj=g-v.T@coeff
    assert (v@proj).abs().max()<2e-4*g.norm().clamp_min(1e-12)
    return proj.reshape(guards.shape[1:]).float()


def predictions(m,x,a):
    p=m.predict(x[:,:3],a)
    q=m.predict(torch.cat((x[:,:2],p[:,1:2]),1),a)[:,-1]
    return p,q


def training_error(m,x,a):
    p,q=predictions(m,x,a)
    return (p-x[:,1:]).square().mean((1,2))+(q-x[:,3]).square().mean(-1)


def run(task,confirm=False):
    ids,z,u=training_data(task,set())
    s=logged_states(task)
    tests=test_sets(task,set(ids))
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        tickids=f['ids']
    assert set(tickids).isdisjoint(ids)
    if confirm:
        from native_twelve_geometry import native_bank
        tests={'natural':tests['natural'],'independent_twelve':native_bank(task)}
        np.testing.assert_array_equal(tests['independent_twelve'][0],tickids)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    ac=m.action_encoder(u).detach()
    head=m.pred_proj.net[-1]
    initial={k:v.clone() for k,v in head.state_dict().items()}
    dim=z.shape[-1]
    sig=SIGReg(num_proj=128)
    stages={t:{} for t in tests}
    out={'pool':ids.tolist(),'test':{k:v[0] for k,v in tests.items()},'seeds':{},'steps':48}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(z),generator=gen)
        fit,held=order[:80],order[80:]
        std=s[fit][torch.isfinite(s[fit]).all(-1)].std(0).clamp_min(1e-5)
        batches=[]
        for _ in range(48):
            ix=fit[torch.randperm(len(fit),generator=gen)[:12]]
            time=torch.randint(3,(len(ix),1),generator=gen)+torch.arange(4)
            batches.append((ix,time,pairs(s[ix],gen)))
        row={'fit':ids[fit].tolist(),'held':ids[held].tolist(),'arms':{}}
        modes=('ordinary','direct','protected') if confirm else ('ordinary','direct','protected','mean','unrelated','shuffled')
        for mode in modes:
            torch.manual_seed(seed+211)
            head.load_state_dict(initial)
            head.requires_grad_(True)
            transform=torch.eye(dim,requires_grad=True)
            opt=torch.optim.AdamW([{'params':[transform],'lr':8e-5},{'params':head.parameters(),'lr':5e-5}],weight_decay=0.)
            retention=[]
            leakage=[]
            for step,(ix,t,(i,k,j,l)) in enumerate(batches):
                src=z[ix[:,None],t]
                x=src@transform
                base=training_error(m,x,ac[ix[:,None],t[:,:3]])
                extra=torch.zeros_like(transform)
                if mode!='ordinary':
                    # Original model is in evaluation mode, so episode losses are independent.
                    # One VJP extracts the derivative of every clip with respect to all its four input encodings.
                    gx,=torch.autograd.grad(base.sum(),x,retain_graph=True)
                    guards=src.transpose(1,2)@gx
                    dist=(z[ix[i],k]-z[ix[j],l])@transform
                    physical=s[ix]
                    if mode=='shuffled':
                        physical=physical.clone()
                        for mask in (torch.isfinite(s[ix,1,0]),~torch.isfinite(s[ix,1,0])):
                            ww=mask.nonzero()[:,0]
                            physical[ww]=s[ix[ww.roll(1)]]
                    state=((physical[i,k]-physical[j,l])/std).square().sum(-1)
                    latent=dist.square().sum(-1)
                    corr=F.cosine_similarity(latent-latent.mean(),(state-state.mean()).float(),dim=0)
                    raw,=torch.autograd.grad(-corr,transform)
                    if mode in ('protected','shuffled'):
                        extra=null_gradient(raw,guards)
                    elif mode=='mean':
                        extra=null_gradient(raw,guards.mean(0,keepdim=True))
                    elif mode=='unrelated':
                        extra=null_gradient(raw,guards.roll(7,-1))
                    else:
                        extra=raw
                    retention.append(float(extra.norm()/raw.norm().clamp_min(1e-12)))
                    extra=extra*(.005/extra.norm().clamp_min(1e-12))
                    angles=F.cosine_similarity(guards.flatten(1),extra.flatten()[None],dim=1)
                    leakage.append(float(angles.abs().max()))
                    if mode=='protected' and step==0:
                        check,=torch.autograd.grad(base[0],transform,retain_graph=True)
                        torch.testing.assert_close(guards[0],check,rtol=1e-4,atol=3e-7)
                base_loss=base.mean()+.09*sig(x.transpose(0,1))
                opt.zero_grad()
                base_loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
                # Add the supervised displacement AFTER Adam so its direction and norm are preserved.
                with torch.no_grad():
                    transform.sub_(extra)
            with torch.no_grad():
                for tag,(_,h,a,cmd,y,phys) in tests.items():
                    pred=rollout(m,h@transform,a,cmd)
                    stages[tag].setdefault(mode,[]).append(score(pred,y@transform,phys))
                held_pred=training_error(m,z[held,:4]@transform,ac[held,:3])
                row['arms'][mode]={'held_prediction_mse_sum':float(held_pred.mean()),
                    'held_sigreg':float(sigmoid_stat(z[held,:4]@transform,(472,155))),
                    'retained':float(np.mean(retention)) if retention else None,
                    'max_guard_cosine':max(leakage) if leakage else None,
                    'visual_projector_change':float((transform-torch.eye(dim)).norm())}
        out['seeds'][str(seed)]=row
    out['scores']={tag:{k:summarize(table,k)['protected'] for k in table if k!='protected'} for tag,table in stages.items()}
    out['baseline_comparisons']={tag:summarize(table,'ordinary') for tag,table in stages.items()}
    if confirm:
        original=json.loads((HERE/f'projector-credit-{task}.json').read_bytes())
        for name in modes:
            np.testing.assert_allclose(out['baseline_comparisons']['natural'][name],original['baseline_comparisons']['natural'][name])
    tag='projector-credit-confirmation' if confirm else 'projector-credit'
    (HERE/f'{tag}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['scores']['natural'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--confirm' in sys.argv)
