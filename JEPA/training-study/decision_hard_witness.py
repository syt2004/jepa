"""Test whether mining plausible rivals in original logs makes an achieved goal informative on unseen actions."""
import json
import numpy as np
import torch
from torch.nn.functional import normalize

from action_plane_summary import summarize
from decision_reachability import closest
from method_pilot import HERE, ROOT, model_for, panel
from middle_gradient_remainder import read
from trace_offset import test_sets
from witness_switch import pair_metrics


def run(task):
    train = [panel(task,ROOT/name/task/'observations.npz') for name in ('prospective','timing','replication')]
    commands = torch.cat([v[1][:,2] for v in train])
    ids = {int(i) for v in train for i in v[2]}
    perm = torch.randperm(len(commands),generator=torch.Generator().manual_seed(117))
    donors = commands[perm[:48]]
    m = model_for(task,donors.shape[-1]//5).eval().requires_grad_(False)
    result = {}
    for tag,(start,h,prev,opts,y,phys) in test_sets(task,ids).items():
        opts,y,phys=opts[:,:6],y[:,:6],phys[:,:6,:6]
        n,k,d=y.shape
        with torch.no_grad():
            p=m.predict(h[:,:2],m.action_encoder(prev))[:,-1]
            e=p.double()-h[:,2].double()
            radius=e.norm(dim=1)
            normal=normalize(e,dim=1)
        def predict(source,u,mid):
            acts=m.action_encoder(torch.cat((prev[source],u[:,None]),1))
            return read(m,h[source,:2],acts,mid)
        def many(all_u,mid):
            k0=all_u.shape[1]
            s=torch.arange(n).repeat_interleave(k0)
            flat=all_u.flatten(0,1)
            return torch.cat([predict(s[ix],flat[ix],mid[s[ix]].float()) for ix in torch.arange(len(s)).split(48)]).reshape(n,k0,d)
        with torch.no_grad():
            pool=torch.cat((opts[:,:1],donors[None].expand(n,-1,-1)),1)
            guesses=many(pool,p)
            costs=(guesses.double()-y[:,:1].double()).square().mean(2)
            rank=costs[:,1:].argsort(1)+1
        def score(mid):
            q=many(opts[:,1:],mid).double()
            cost=(q[:,:,None]-y[:,None,1:].double()).square().mean(-1)
            return [pair_metrics(cost.numpy(),phys[:,1:,1:])]
        with torch.no_grad():
            native=score(p)
        tagdata={}
        for mode,rivals in [('uniform',torch.arange(1,6).expand(n,-1)),('mined',rank[:,:5])]:
            pos=torch.cat((torch.zeros(n,1,dtype=torch.long),rivals),1)
            raw=pool[torch.arange(n)[:,None],pos]
            x=p[:,None].expand(n,6,d).reshape(-1,d).detach().requires_grad_(True)
            s=torch.arange(n).repeat_interleave(6)
            pred=torch.cat([predict(s[ix],raw.flatten(0,1)[ix],x[ix]) for ix in torch.arange(len(s)).split(40)])
            loss=(pred.double()-y[s,0].double()).square().mean(1)
            grad,=torch.autograd.grad(loss.sum(),x)
            grad=grad.reshape(n,6,d).double()
            grad-=(grad*normal[:,None]).sum(2,keepdim=True)*normal[:,None]
            costs0=loss.detach().reshape(n,6)
            gap=costs0[:,1:]-costs0[:,:1]
            eps=1e-5*(costs.amax(1)-costs.amin(1))+1e-10
            direction,size=closest(grad[:,1:]-grad[:,:1],eps[:,None]-gap)
            tagdata[mode]={'violations':int((gap<0).any(1).sum()),'budget':{}}
            with torch.no_grad():
                for theta in (.05,.2):
                    lim=radius*theta
                    length=torch.where(size<=lim,torch.minimum(1.1*size,lim),0.)
                    phi=length/radius.clamp_min(1e-16)
                    records={'native':native}
                    repaired={}
                    near=normalize(direction,dim=1)
                    for key,unit in [('witness',near),('ordinary',-normalize(grad[:,0],dim=1)),('reverse',-near)]:
                        mid=h[:,2].double()+e*phi.cos()[:,None]+unit*(radius*phi.sin())[:,None]
                        torch.testing.assert_close((mid-h[:,2].double()).norm(dim=1),radius)
                        records[key]=score(mid)
                        new=(many(raw,mid).double()-y[:,:1].double()).square().mean(2)
                        repaired[key]=int(((gap<0).any(1)&(new[:,:1]<=new[:,1:]).all(1)).sum())
                    tagdata[mode]['budget'][str(theta)]=dict(moved=int((length>1e-10).sum()),
                        restored=repaired,accuracy=summarize(records,'native'),
                        vs_ordinary=summarize(records,'ordinary')['witness'])
        result[tag]=tagdata
    (HERE/f'decision-hard-witness-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,result['natural']['mined'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in ('cube','reacher','pusht','tworooms'):
        run(task)
