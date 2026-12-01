"""Eight ordinary-log steps through the deployed latent dynamics; no pixel encoder tuning."""
import json
import sys

import torch

from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from trace_offset import test_sets
from witness_switch import pair_metrics


def loss_for(m,x,u,mode):
    ac=m.action_encoder(u)
    standard=m.predict(x[:,:3],ac)
    mid=standard[:,1]
    # Re-encode the donor action normally so the student trains its action encoder too.
    alt=torch.cat((ac[:,:2],ac[:,2:].roll(1,0)),1)
    def read(state,actions):
        return m.predict(torch.cat((x[:,:2],state[:,None]),1),actions)[:,-1]
    p,q=read(mid,ac),read(mid,alt)
    with torch.no_grad():
        diff=p-read(x[:,2],ac)
        wt=(((p-x[:,3])*diff).sum(-1,keepdim=True)/diff.square().sum(-1,keepdim=True).clamp_min(1e-20)).clamp(0,1)
        w={'ordinary':wt,'one':wt,'fitted':wt,'wrong_start':wt.roll(1,0),
           'predicted':torch.zeros_like(wt),'observed':torch.ones_like(wt)}[mode]
        state=mid+w*(x[:,2]-mid)
        target=x[:,3]+read(state,alt)-read(state,ac)
    native=(standard-x[:,1:]).square().mean()
    factual=(p-x[:,3]).square().mean()
    extra=(q-target).square().mean()
    if mode=='one':
        return native+0*(factual+extra)
    if mode=='ordinary':
        return native+factual+0*extra
    return native+.5*(factual+extra)


def run(task, objective=loss_for, modes=('one','ordinary','predicted','observed','wrong_start','fitted'),
        output_name='factual-action-anchor-dynamics',prepare_split=None):
    ids,z,u=training_data(task,set())
    twelve=native_bank(task)
    panels={'six':test_sets(task,set(ids)|set(twelve[0]))['natural'],'twelve':twelve}
    assert all(set(ids).isdisjoint(v[0]) for v in panels.values())
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    modules=(m.action_encoder,m.predictor,m.pred_proj)
    params=[p for module in modules for p in module.requires_grad_(True).parameters()]
    init=[{k:v.clone() for k,v in mod.state_dict().items()} for mod in modules]
    seeds=[523,1537,3929,6151,8191,12007]
    rows={tag:{} for tag in panels}
    hold={}
    for seed in seeds:
        rng=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(ids),generator=rng)
        fit,test=perm[:80],perm[80:]
        if prepare_split is not None:
            for mod,state in zip(modules,init):
                mod.load_state_dict(state)
            objective=prepare_split(m,z[fit],u[fit])
        batches=[(fit[torch.randperm(len(fit),generator=rng)[:16]],
                  torch.randint(3,(16,1),generator=rng)+torch.arange(4)) for _ in range(8)]
        for mode in modes:
            for mod,state in zip(modules,init):
                mod.load_state_dict(state)
            opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.001)
            for ix,t in batches:
                loss=objective(m,z[ix[:,None],t],u[ix[:,None],t[:,:3]],mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                err=[]
                native_err=[]
                for t in range(3):
                    a=m.action_encoder(u[test,t:t+3])
                    ctx=z[test,t:t+2]
                    mid=m.predict(ctx,a[:,:2])[:,-1:]
                    end=m.predict(torch.cat((ctx,mid),1),a)[:,-1]
                    err.append((end-z[test,t+3]).square().mean(1))
                    if objective is not loss_for:
                        pred=m.predict(z[test,t:t+3],a)
                        native_err.append((pred-z[test,t+1:t+4]).square().mean((1,2)))
                record={'ids':ids[test].tolist(),'mse':torch.stack(err).mean(0).tolist()}
                if native_err:
                    record['one_mse']=torch.stack(native_err).mean(0).tolist()
                hold.setdefault(mode,[]).append(record)
                for tag,(_,h,pre,cmd,y,dist) in panels.items():
                    p=rollout(m,h,pre,cmd).double()
                    cost=(p[:,:,None]-y[:,None]).square().mean(-1)
                    row=pair_metrics(cost.numpy(),dist)
                    e=p-y
                    row.update(mse=e.square().mean((1,2)).tolist(),
                               contrast=(e-e.mean(1,keepdim=True)).square().mean((1,2)).tolist())
                    rows[tag].setdefault(mode,[]).append(row)
    out={'seeds':seeds,'train_pool':ids.tolist(),'steps':8,'logged_holdout':hold,'rows':rows,
         'test':{tag:p[0] for tag,p in panels.items()}}
    (HERE/f'{output_name}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,'done',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
