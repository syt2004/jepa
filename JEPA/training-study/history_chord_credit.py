"""Do finite changes in genuine predictions of the same frame calibrate future credit?"""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, SEEDS, model_for
from native_twelve_geometry import native_bank
from terminal_credit_step import contrast
from trace_offset import test_sets
from witness_switch import pair_metrics


def dot(a,b):
    return (a*b).sum(-1,keepdim=True)


def unit(x):
    return torch.nn.functional.normalize(x,dim=-1,eps=1e-16)


def credit(model,h,pre,mid,real,cmd,y,holdout):
    n,k=cmd.shape[:2]
    def expand(v):
        return v.repeat_interleave(k,0)
    with torch.no_grad():
        a=model.action_encoder(pre)
        short=model.predict(h[:,1:2],a[:,1:2])[:,-1]
        actions=model.action_encoder(torch.cat((expand(pre),cmd.flatten(0,1)[:,None]),1))
    def read(v):
        return model.predict(torch.cat((expand(h),v[:,None]),1),actions)[:,-1].reshape(n,k,-1)
    x=expand(mid.detach()).requires_grad_()
    p=read(x)
    e=(p.detach()-y)*(2/p.shape[-1])
    g=torch.autograd.grad(p,x,e)[0].reshape_as(y).double()
    with torch.no_grad():
        def work(q):
            return dot(e.double(),(read(expand(q))-p).double())
        a=(real-mid.detach()).double()[:,None]
        b=(short-mid.detach()).double()[:,None]
        ra=unit(a)
        perp=b-ra*dot(ra,b)
        rb=unit(perp)
        wa,wb=work(real),work(short)
        radial=g+ra*((wa-dot(g,a))/a.norm(dim=-1,keepdim=True).clamp_min(1e-16))
        turn=rb*((wb-dot(radial,b))/perp.norm(dim=-1,keepdim=True).clamp_min(1e-16))
        two=radial+turn
        torch.testing.assert_close(dot(two,a),wa,rtol=2e-6,atol=2e-7)
        torch.testing.assert_close(dot(two,b),wb,rtol=2e-6,atol=2e-7)
        dirs={'ordinary':g,'radial':radial,'two':two,'mirror':radial-turn}
        if not holdout:
            return dirs
        # Change the preceding observation to its own one-step prediction.
        early=model.predict(h[:,:1],model.action_encoder(pre[:,:1]))[:,-1:]
        rolling=model.predict(torch.cat((h[:,:1],early),1),model.action_encoder(pre))[:,-1]
        test=(rolling-mid.detach()).double()[:,None]
        observed=work(rolling)
        errors={key:(dot(d,test)-observed).square().mean((1,2)).numpy() for key,d in dirs.items()}
        # Exact finite control: match the ordinary step's radial component and length.
        # The resulting middle-to-target distances then also match.
        fixed=dot(g,ra)*ra
        tang=g-fixed
        matched={key:fixed+tang.norm(dim=-1,keepdim=True)*unit(d-dot(d,ra)*ra) for key,d in dirs.items()}
        for d in matched.values():
            torch.testing.assert_close(d.norm(dim=-1),g.norm(dim=-1),rtol=2e-6,atol=1e-10)
            torch.testing.assert_close(dot(d,a),dot(g,a),rtol=2e-6,atol=1e-9)
        return errors,matched,ra,rb


def diagnose(model,panel):
    ids,h,pre,cmd,y,_=panel
    n,k=cmd.shape[:2]
    sec,losses={},{}
    for i in range(0,n,8):
        ix=slice(i,i+8)
        hist=h[ix,:2]
        real=h[ix,2]
        prev=pre[ix]
        opts=cmd[ix]
        true=y[ix]
        with torch.no_grad():
            mid=model.predict(hist,model.action_encoder(prev))[:,-1]
        scores,dirs,_,_=credit(model,hist,prev,mid,real,opts,true,True)
        for key,v in scores.items():
            sec.setdefault(key,[]).append(v)
        length=.1*(real-mid).norm(dim=-1)[:,None,None]
        b=len(mid)
        keep=~torch.eye(k,dtype=torch.bool)
        for key in ('base','ordinary','two','mirror'):
            change=torch.zeros_like(dirs['two']) if key=='base' else unit(dirs[key])
            z=mid[:,None]-change.float()*length
            ctx=torch.cat((hist.repeat_interleave(k,0),z.flatten(0,1)[:,None]),1)
            with torch.no_grad():
                act=opts[:,None].expand(b,k,k,-1).reshape(-1,1,opts.shape[-1])
                raw=torch.cat((prev.repeat_interleave(k*k,0),act),1)
                p=model.predict(ctx.repeat_interleave(k,0),model.action_encoder(raw))[:,-1].reshape(b,k,k,-1)
                val=(p.double()-true.double()[:,None]).square().mean(-1)[:,keep].mean(-1).numpy()
            losses.setdefault(key,[]).append(val)
    s={k:np.concatenate(v) for k,v in sec.items()}
    l={k:np.concatenate(v) for k,v in losses.items()}
    return {'ids':ids,'chord':{k:contrast(s['ordinary'],v,s['two']) for k,v in s.items()},
            'held_actions':{k:contrast(l['base'],v,l['two']) for k,v in l.items()}}


def opportunity(model,panel):
    _,h,pre,cmd,y,_=panel
    k=cmd.shape[1]
    totals={}
    for i in range(0,len(h),8):
        hist=h[i:i+8,:2]
        real=h[i:i+8,2]
        prev,opts,true=pre[i:i+8],cmd[i:i+8],y[i:i+8]
        with torch.no_grad():
            mid=model.predict(hist,model.action_encoder(prev))[:,-1]
        _,dirs,rad,alt=credit(model,hist,prev,mid,real,opts,true,True)
        g=dirs['ordinary']
        target=(g.sum(1,keepdim=True)-g)/(k-1)
        gt=unit(g-dot(g,rad)*rad)
        tg=target-dot(target,rad)*rad
        def second(v):
            v=v-dot(v,rad)*rad
            return unit(v-dot(v,gt)*gt)
        a=dot(gt,tg)
        def maximum(axis):
            return torch.hypot(a,dot(second(axis),tg))
        # The loss gradient uses a per-coordinate mean. A unit-length intervention
        # must preserve the angle to the known middle error for every factual action.
        scale=(real-mid).norm(dim=-1)[:,None,None]*.1
        length=(g-dot(g,rad)*rad).norm(dim=-1,keepdim=True)/g.norm(dim=-1,keepdim=True).clamp_min(1e-20)
        full=tg.norm(dim=-1,keepdim=True)
        tangent=lambda d:unit(d-dot(d,rad)*rad)
        vals={'full':full,'prefix':maximum(alt),'donor':maximum(alt.roll(1,0)),
              'learned':dot(tangent(dirs['two']),tg)}
        for key,value in vals.items():
            result=((value-a)*length*scale).mean((1,2)).detach().numpy()
            totals.setdefault(key,[]).append(result)
    arr={k:np.concatenate(v) for k,v in totals.items()}
    base=arr['full']
    zero=np.zeros_like(base)
    return {k:contrast(base,v,zero) for k,v in arr.items()} | {'prefix_over_donor':contrast(base,arr['prefix'],arr['donor'])}


def run(task,train,ceiling=False):
    native=native_bank(task)
    sets=test_sets(task,set(native[0]))
    ids,z,u=training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in [native,*sets.values()])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    if ceiling:
        out={tag:opportunity(m,panel) for tag,panel in sets.items()}
        (HERE/f'history-chord-opportunity-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,out['shared'],flush=True)
        return
    path=HERE/f'history-chord-credit-{task}.json'
    if not train:
        out={tag:diagnose(m,panel) for tag,panel in sets.items()}
        path.write_text(json.dumps(out,allow_nan=False))
        print(task,out['shared']['chord']['ordinary'],out['shared']['held_actions']['ordinary'],flush=True)
        return
    head=m.pred_proj.net[-1]
    init={k:v.detach().clone() for k,v in head.state_dict().items()}
    panels={'six':sets['natural'],'twelve':native}
    rows={tag:{} for tag in panels}
    for seed in SEEDS:
        for mode in ('ordinary','radial','two','mirror'):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            rng=torch.Generator().manual_seed(seed)
            for _ in range(16):
                idx=torch.randperm(len(z),generator=rng)[:16]
                t=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                x,raw=z[idx[:,None],t],u[idx[:,None],t[:,:3]]
                ac=m.action_encoder(raw)
                p=m.predict(x[:,:3],ac)
                mid=p[:,1]
                end=m.predict(torch.cat((x[:,:2],mid[:,None]),1),ac)[:,-1]
                loss=(p-x[:,1:]).square().mean()+(end-x[:,3]).square().mean()
                vec=credit(m,x[:,:2],raw[:,:2],mid,x[:,2],raw[:,2:3],x[:,3:4],False)
                delta=(vec[mode]-vec['ordinary'])[:,0].to(mid)
                loss=loss+dot(mid,delta).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
            with torch.no_grad():
                for tag,(_,h,pre,options,y,d) in panels.items():
                    pred=rollout(m,h,pre,options)
                    cost=(pred.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
                    rows[tag].setdefault(mode,[]).append(pair_metrics(cost.numpy(),d))
    out={tag:{ref:summarize(v,ref) for ref in ('ordinary','radial','mirror')} for tag,v in rows.items()}
    out.update(train_ids=ids.tolist(),seeds=list(SEEDS),test_ids={t:p[0] for t,p in panels.items()})
    (HERE/f'history-chord-train-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['twelve']['ordinary']['two'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if not s.startswith('--')):
        run(task,'--train' in sys.argv,'--ceiling' in sys.argv)
