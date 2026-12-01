"""Change a forecast's correction direction while preserving each logged squared error."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_plane_summary import summarize
from forecast_rotation import training_data, score
from goal_log_odds import rollout
from latent_twist import teacher, sigmoid_stat
from method_pilot import HERE, ROOT, SEEDS, model_for
from task_units import FIELD, native, encode_state
from trace_offset import test_sets
from witness_switch import pair_metrics


def logged_states(task):
    obs=[]
    for name in ('prospective','timing','replication'):
        with np.load(ROOT/name/task/'observations.npz') as f:
            raw=f[FIELD[task]]
            n=len(f['eps'])
            states=native(task,raw)
            s=torch.from_numpy(encode_state(task,states)).double()
            if name=='prospective':
                known=torch.full((n,6,s.shape[-1]),torch.nan,dtype=s.dtype)
                known[:,[0,5]]=s[:2*n].reshape(n,2,-1)
            else:
                known=s[2*n:8*n].reshape(n,6,-1)
            obs.append(known)
    return torch.cat(obs)


def proposed_change(z,s,gen):
    # Exactly half local and half cross-episode pairs, same metric family in all controls.
    good=torch.isfinite(s).all(-1)
    sd=s[good].std(0).clamp_min(1e-5)
    e,t=good.nonzero().T
    pairs=torch.triu_indices(len(e),len(e),1)
    inside=e[pairs[0]]==e[pairs[1]]
    pick=lambda pool:pool[torch.randint(len(pool),(1024,),generator=gen)]
    i,j=pairs[:,torch.cat((pick(inside.nonzero()[:,0]),pick((~inside).nonzero()[:,0])))]
    delta=(z[e[i],t[i]]-z[e[j],t[j]]).double()
    target=((s[e[i],t[i]]-s[e[j],t[j]])/sd).square().sum(-1)
    observed=delta.square().sum(-1).requires_grad_()
    corr=F.cosine_similarity(observed-observed.mean(),target-target.mean(),dim=0)
    weights,=torch.autograd.grad(corr,observed)
    change=delta.T@(weights[:,None]*delta)
    return (change+change.T)/2


def protect(change,residuals):
    e=F.normalize(residuals.flatten(0,-2).double(),dim=-1)
    gram=(e@e.T).square()
    vals,vec=torch.linalg.eigh(gram)
    keep=vals>vals[-1]*1e-10
    rhs=((e@change)*e).sum(-1)
    dual=vec[:,keep]@((vec[:,keep].T@rhs)/vals[keep])
    answer=change-e.T@(dual[:,None]*e)
    assert float(((e@answer)*e).sum(-1).abs().max())<2e-6*max(float(change.norm()),1e-10)
    return answer


def unit_change(change):
    return change/torch.linalg.eigvalsh(change).abs().max().clamp_min(1e-16)


def metrics(native_pred,goals,truth,change):
    d=(native_pred[:,:,None]-goals[:,None]).double()
    return pair_metrics((d.square().mean(-1)+((d@change)*d).mean(-1)).numpy(),truth)


def relative_drift(err,change):
    e=err.flatten(0,-2).double()
    v=((e@change)*e).sum(-1)
    return {'mean_pct':100*float(v.sum()/e.square().sum()),
            'median_abs_pct':100*float((v.abs()/e.square().sum(-1).clamp_min(1e-15)).median()),
            'max_abs_pct':100*float((v.abs()/e.square().sum(-1).clamp_min(1e-15)).max())}


def run(task):
    ids,z,u=training_data(task,set())
    states=logged_states(task)
    tests=test_sets(task,set(ids))
    assert all(set(ids).isdisjoint(v[0]) for v in tests.values())
    with np.load(HERE/f'tick-pixels-{task}.npz') as archive:
        assert set(ids).isdisjoint(archive['ids'])
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    with torch.no_grad():
        ac=model.action_encoder(u)
        forecast,x=teacher(model,z,u)
        err=forecast-x[:,:,1:]
        native_rows={tag:(rollout(model,h,a,cmd),y,phys) for tag,(_,h,a,cmd,y,phys) in tests.items()}
    head=model.pred_proj.net[-1]
    initial={k:v.detach().clone() for k,v in head.state_dict().items()}
    d=z.shape[-1]
    eye=torch.eye(d,dtype=torch.double)
    result={'pool':ids.tolist(),'held':{k:v[0] for k,v in tests.items()},'seeds':{}}
    readers={tag:{} for tag in tests}
    writers={tag:{} for tag in tests}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=gen)
        bank,fit,check=order[:40],order[40:88],order[88:]
        raw=proposed_change(z[bank],states[bank],gen)
        # Shuffle episodes within availability strata to keep the same observed timestamps.
        bad=states[bank].clone()
        for mask in (torch.isfinite(bad[:,1,0]),~torch.isfinite(bad[:,1,0])):
            ix=mask.nonzero()[:,0]
            bad[ix]=bad[ix].roll(1,0)
        fake=proposed_change(z[bank],bad,torch.Generator().manual_seed(seed+13))
        # A fixed matched norm keeps the bound on all metric eigenvalues in [0.2,1.8].
        raw=unit_change(raw)
        pool_err=err[fit].flatten(0,-2).double()
        lock=protect(raw,pool_err)
        rot=torch.linalg.qr(torch.randn(d,d,generator=gen,dtype=torch.double)).Q
        methods={'original':torch.zeros_like(raw),'direct':raw,'protected':lock,
                 'unrelated_errors':protect(raw,pool_err@rot)}
        methods={k:.8*unit_change(v) for k,v in methods.items()}
        row={'state_fit':ids[bank].tolist(),'predictor_fit':ids[fit].tolist(),'check':ids[check].tolist(),
             'retained_gradient_energy':float(lock.square().sum()/raw.square().sum()),'chart':{},'training':{}}
        for k,change in methods.items():
            vals,vec=torch.linalg.eigh(eye+change)
            root=(vec*vals.sqrt())@vec.T
            assert vals.min()>.19 and vals.max()<1.81
            before=sigmoid_stat(z[check,:4],(3481,3482))
            after=sigmoid_stat((z[check,:4].double()@root).float(),(3481,3482))
            row['chart'][k]={'fit':relative_drift(pool_err,change),'check':relative_drift(err[check],change),
                'sigreg_pct':100*float(after/before-1)}
            for tag,(p,y,physical) in native_rows.items():
                readers[tag].setdefault(k,[]).append(metrics(p,y,physical,change))
        batches=[(fit[torch.randperm(len(fit),generator=gen)[:12]],torch.randint(3,(12,1),generator=gen)+torch.arange(4)) for _ in range(32)]
        for mode in ('ordinary','direct','protected','opposite','shuffled_state','radial'):
            head.load_state_dict(initial)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            fraction=[]
            for ix,t in batches:
                h=z[ix[:,None],t]
                a=ac[ix[:,None],t[:,:3]]
                one=model.predict(h[:,:3],a)
                q=model.predict(torch.cat((h[:,:2],one[:,1:2]),1),a)[:,-1:]
                # Three one-step targets and one two-step target, same in all arms.
                e=torch.cat((one-h[:,1:],q-h[:,3:4]),1)
                # Match ordinary teacher MSE + ordinary two-step MSE.
                w=e.new_tensor([1/3,1/3,1/3,1])
                loss=(e.square().mean(-1)*w).sum(-1).mean()
                if mode!='ordinary':
                    flat=e.detach().flatten(0,1).double()
                    proposal=unit_change(fake) if mode=='shuffled_state' else raw
                    change=protect(proposal,flat) if mode in ('protected','opposite','shuffled_state','radial') else proposal
                    correction=flat@change
                    if mode=='radial':
                        correction=F.normalize(flat,dim=-1)*correction.norm(dim=-1,keepdim=True)
                    if mode=='opposite':
                        correction=-correction
                    scale=.25*flat.norm()/correction.norm().clamp_min(1e-15)
                    correction=(scale*correction).reshape_as(e).to(e)
                    if mode in ('protected','opposite','shuffled_state'):
                        cosine=F.cosine_similarity(e.detach(),correction,dim=-1).abs().max()
                        assert cosine<1e-4
                    fraction.append(float(correction.norm()/e.detach().norm()))
                    # Linear surrogate writes the chosen vector to the backward pass only.
                    g=(2*(e-e.detach())*correction).mean(-1)
                    loss=loss+(g*w).sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
            row['training'][mode]={'update_norm':float((head.weight.detach()-initial['weight']).norm()),'relative_extra_gradient':np.mean(fraction) if fraction else 0.}
            with torch.no_grad():
                for tag,(_,h,a,cmd,y,phys) in tests.items():
                    p=rollout(model,h,a,cmd)
                    writers[tag].setdefault(mode,[]).append(score(p,y,phys))
        result['seeds'][str(seed)]=row
    for name,rows in [('chart',readers),('training',writers)]:
        result[name]={tag:{ref:summarize(series,ref)['protected'] for ref in series if ref!='protected'} for tag,series in rows.items()}
        if name=='training':
            result['training_mse']={tag:{ref:float(np.mean([q['mse'] for q in v])) for ref,v in series.items()} for tag,series in rows.items()}
    (HERE/f'equal-loss-geometry-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,result['chart']['natural']['original'],result['training']['natural']['ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
