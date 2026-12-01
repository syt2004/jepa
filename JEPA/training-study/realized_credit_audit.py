"""Re-read the actual updated writer with a frozen reader to audit the local guarantee."""
import json
import sys
import torch
from episodic_displacement import hidden
from method_pilot import HERE,ROOT,model_for,panel
from realized_credit import correct,witnesses
from shared_goal_gradient import route


def audit(task):
    z,u,ids=panel(task,ROOT/'prospective'/task/'observations.npz')
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    layer=m.pred_proj.net[-1]
    orig={k:v.clone() for k,v in layer.state_dict().items()}
    a=m.action_encoder(u)
    out={}
    for key,indices in enumerate(torch.randperm(len(z),generator=torch.Generator().manual_seed(63905)).split(16)):
        if len(indices)<8:
            continue
        x=z[indices,:4]
        ac=a[indices,:3]
        def state():
            return m.predict(x[:,:2],ac[:,:2])[:,-1]
        def gap(v):
            actions=torch.cat([torch.cat((ac[:,:-1],ac[:,-1:].roll(s,0)),1) for s in (0,2,4,6)])
            states=torch.cat((x[:,:2],v[:,None]),1).repeat(4,1,1)
            pred=m.predict(states,actions)[:,-1].reshape(4,len(x),-1)
            cost=(pred-x[:,3]).square().mean(-1)
            return (cost[1:]-cost[:1]).T
        cases={}
        for mode in ('ordinary','cone','post','reverse'):
            layer.load_state_dict(orig)
            layer.requires_grad_(True)
            optim=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            p=m.predict(x[:,:3],ac)
            mid=p[:,1]
            nxt=m.predict(torch.cat((x[:,:2],mid[:,None]),1),ac)[:,-1]
            loss=(nxt-x[:,3]).square().mean()
            n,sign=witnesses(m,x[:,:2],ac,mid,x[:,2],x[:,3])
            if mode=='cone':
                loss=loss+route(m,x[:,:2],ac,mid,x[:,3],loss,'cone',x[:,2])
            loss=loss+(p-x[:,1:]).square().mean()
            with torch.no_grad():
                start=mid.detach().clone()
                d=gap(start)-gap(x[:,2])
                features=hidden(m,x[:,:2],ac[:,:2])[:,-1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(),1.)
            optim.step()
            with torch.no_grad():
                candidate=state()-start
                if mode in ('post','reverse'):
                    correct(layer,features,candidate,n,sign,'post_reverse' if mode=='reverse' else 'post_cone')
                actual=state()-start
                layer.load_state_dict(orig)
                loss_gap=gap(start+actual)-gap(x[:,2])
                slope=(n@actual.unsqueeze(-1)).squeeze(-1)*sign
                tol=n.norm(dim=-1)*actual.norm(dim=-1)[:,None]*1e-5+1e-11
                cases[mode]=dict(positive=(slope>tol).sum(1).tolist(),
                                 finite=((loss_gap.abs()-d.abs())>1e-8).sum(1).tolist(),
                                 violation=slope.clamp_min(0).sum(1).tolist(),
                                 step=actual.norm(dim=-1).tolist())
        out[str(key)]=cases
    (HERE/f'shared-goal-realized-audit-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        audit(task)
