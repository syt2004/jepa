"""Test on physically realized, unrevealed goals when supervision used just one goal."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,model_for
from shared_goal_gradient import cone,project


def run(task):
    stem='aligned-natural' if task=='reacher' else 'choice-branches'
    with np.load(HERE/f'{stem}-{task}.npz') as f:
        ids=f['ids'].tolist()
        pre,act,opts,y=[torch.tensor(f[k]) for k in ('pre','prefix','branches','end')]
    n,k,d=y.shape
    m=model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
    h=pre[:,:-1][:,-3:]
    p=m.predict(h,m.action_encoder(act[:,-h.shape[1]:]))[:,-1]
    cmd=m.action_encoder(torch.cat((act[:,-2:].repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1))
    def read(v):
        x=torch.cat((h[:,-2:].repeat_interleave(k,0),v.reshape(-1,1,d)),1)
        return torch.cat([m.predict(a,b)[:,-1] for a,b in zip(x.split(64),cmd.split(64))]).reshape_as(y)
    def menu(out):
        cost=(out[:,:,None].double()-y[:,None].double()).square().mean(-1)
        return cost-cost[:,:1]
    at=p[:,None].repeat(1,k,1).requires_grad_()
    base=read(at)
    start=menu(base).detach()
    teacher=menu(read(pre[:,-1:, :].expand_as(y))).detach()
    goal0=(base-y[:,:1]).square().mean(-1)
    grads,=torch.autograd.grad(goal0.sum(),at)
    g=grads[:,0]
    # Use three commands to define the constraint, and test a different command
    # and a different goal, also different from the executed command.
    data={}
    for j in range(5):
        ix=(torch.arange(5)+j)%5+1
        fit=ix[:3]
        actions,goals=ix[3:],ix[3:].flip(0)
        B=grads[:,fit]-g[:,None]
        s=(start[:,fit,0]-teacher[:,fit,0]).sign()
        u=project(g,B)
        size=.1*(p-pre[:,-1]).norm(dim=-1,keepdim=True)*u.norm(dim=-1,keepdim=True)/g.norm(dim=-1,keepdim=True).clamp_min(1e-20)
        row={}
        for name,v in [('ordinary',g),('equal',u),('cone',cone(g,B,s)),('reverse',cone(g,B,-s))]:
            dstate=torch.nn.functional.normalize(v,dim=-1)*size
            end=read((p-dstate)[:,None].expand_as(y))
            delta=menu(end)-start
            df=end.double()-base.detach().double()
            term=-2*((df[:,actions]-df[:,:1])*(y[:,goals].double()-y[:,:1].double())).mean(-1)
            torch.testing.assert_close(delta[:,actions,goals],delta[:,actions,0]+term,rtol=1e-6,atol=2e-10)
            def measured(x):
                return x.square().mean(1).detach().tolist()
            row[name]=dict(known=measured(delta[:,actions,0]),unseen=measured(delta[:,actions,goals]),
                           new_term=measured(term),known_error=measured(menu(end)[:,actions,0]-teacher[:,actions,0]),
                           unseen_error=measured(menu(end)[:,actions,goals]-teacher[:,actions,goals]))
        data[str(j)]=row
    (HERE/f'shared-goal-transfer-{task}.json').write_text(json.dumps(dict(ids=ids,rows=data),allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
