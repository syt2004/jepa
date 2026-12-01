"""Cross-trajectory calibration of the part of a two-step target along a past revision."""
import json
import sys
import torch
import numpy as np
from action_plane_summary import summarize
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,SEEDS,model_for,panel
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def replacements(direction,observed,next_revision):
    energy=direction.square().sum(-1,keepdim=True)
    def inner(v):
        return (v*direction).sum(-1,keepdim=True)
    def other(v):
        return (v.sum(0,keepdim=True)-v)/(energy.sum()-energy).clamp_min(1e-16)
    target=inner(observed)/energy.clamp_min(1e-16)
    return {key:(b-target)*direction for key,b in {
        'ordinary':target,'remove':0.,'endpoint':other(inner(observed)),
        'revision':other(inner(next_revision))}.items()}


def run(task):
    ids,z,u=training_data(task,set())
    native=native_bank(task)
    tests=test_sets(task,set(native[0]))
    hz,hu,hi=panel(task,HERE/f'fresh-{task}.npz')
    assert set(ids).isdisjoint(hi) and all(set(ids).isdisjoint(p[0]) for p in [native,*tests.values()])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    ha=m.action_encoder(hu).detach()
    head=m.pred_proj.net[-1]
    init={k:v.detach().clone() for k,v in head.state_dict().items()}
    groups={'six':tests['natural'],'twelve':native}
    rows={k:{} for k in groups}
    future={}
    for seed in SEEDS:
        for mode in ('ordinary','remove','endpoint','revision'):
            rng=torch.Generator().manual_seed(seed)
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for _ in range(24):
                ix=torch.randperm(len(z),generator=rng)[:16]
                tt=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                x=z[ix[:,None],tt]
                raw=u[ix[:,None],tt[:,:3]]
                a=m.action_encoder(raw)
                pred=m.predict(x[:,:3],a)
                p=m.predict(torch.cat((x[:,:2],pred[:,1:2]),1),a)[:,-1]
                with torch.no_grad():
                    h=torch.cat((x[:,:1],pred[:,:1]),1)
                    mid=m.predict(h,a[:,:2])[:,-1:]
                    q=m.predict(torch.cat((h,mid),1),a)[:,-1]
                    added=replacements(p-q,x[:,3]-p,pred[:,2]-p)[mode]
                    target=x[:,3]+added
                loss=(pred-x[:,1:]).square().mean()+(p-target).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
            with torch.no_grad():
                cur=hz[:,:1]
                err=[]
                for j in range(5):
                    y=m.predict(cur[:,-3:],ha[:,max(0,j-2):j+1])[:,-1:]
                    err.append((y[:,0]-hz[:,j+1]).double().square().mean(-1))
                    cur=torch.cat((cur,y),1)
                future.setdefault(mode,[]).append(torch.stack(err,1).mean(1).numpy())
                for tag,(_,h,pre,cmd,y,phys) in groups.items():
                    p=rollout(m,h,pre,cmd)
                    cost=(p.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
                    rows[tag].setdefault(mode,[]).append(pair_metrics(cost.numpy(),phys))
    vals={k:np.mean(v,0) for k,v in future.items()}
    out={'train':ids.tolist(),'physical_ids':{k:p[0] for k,p in groups.items()},'open_loop_ids':hi.tolist(),
         'seeds':list(SEEDS),'iterations':24,
         'five_step':{k:ratios(100*(v-vals['revision']),v) for k,v in vals.items()},
         'physical':{tag:{ref:summarize(v,ref)['revision'] for ref in ('ordinary','remove','endpoint')} for tag,v in rows.items()}}
    (HERE/f'news-component-pilot-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['five_step']['ordinary'],out['physical'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
