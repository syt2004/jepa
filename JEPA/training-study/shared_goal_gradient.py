"""Route an achieved-goal loss through a middle state without changing local cost gaps."""
import torch
from itertools import combinations


def project(gradient, contrasts):
    work=contrasts.double()
    _,singular,axes=torch.linalg.svd(work,full_matrices=False)
    active=singular>singular[:,:1]*1e-6
    g=gradient.double()
    coeff=(axes@g.unsqueeze(-1)).squeeze(-1)*active
    return (g-(coeff[:,None]@axes).squeeze(1)).to(gradient)


def cone(gradient,contrasts,signs):
    # The nearest feasible point lies on a face. Three candidate commands
    # yield only eight possible active sets, including the unconstrained one.
    g=gradient.double()
    rows=torch.nn.functional.normalize(contrasts.double(),dim=-1,eps=1e-30)
    values=[torch.zeros_like(g),g]
    for count in range(1,rows.shape[1]+1):
        for subset in combinations(range(rows.shape[1]),count):
            values.append(project(g,rows[:,list(subset)]))
    bank=torch.stack(values,1)
    slopes=bank@rows.transpose(1,2)
    tolerance=1e-8*g.norm(dim=-1)[:,None,None]+1e-18
    allowed=torch.where(signs[:,None]!=0,slopes*signs[:,None]>=-tolerance,slopes.abs()<=tolerance).all(-1)
    cost=(bank-g[:,None]).square().sum(-1).masked_fill(~allowed,float('inf'))
    return bank[torch.arange(len(g),device=g.device),cost.argmin(1)].to(gradient)


def route(model,previous,action,middle,goal,end_loss,mode,observed=None):
    factual,=torch.autograd.grad(end_loss,middle,retain_graph=True)
    if mode=='stop':
        proposed=torch.zeros_like(factual)
    else:
        b=len(middle)
        alt=torch.cat([torch.cat((action[:,:-1],action[:,-1:].roll(shift,0)),1)
                       for shift in (2,4,6)]).detach()
        z=middle.detach().repeat(3,1).requires_grad_()
        context=torch.cat((previous.detach().repeat(3,1,1),z[:,None]),1)
        q=model.predict(context,alt)[:,-1]
        loss=(q-goal.detach().repeat(3,1)).square().mean(-1).sum()/b
        grads,=torch.autograd.grad(loss,z)
        contrasts=grads.reshape(3,b,-1).transpose(0,1)-factual[:,None]
        if mode.startswith('cone'):
            with torch.no_grad():
                history=torch.cat((previous,middle[:,None]),1)
                fact=model.predict(history,action)[:,-1]
                actual=torch.cat((previous,observed[:,None]),1).repeat(4,1,1)
                all_ac=torch.cat((action,alt))
                ref=model.predict(actual,all_ac)[:,-1].reshape(4,b,-1)
                gap=(q.detach().reshape(3,b,-1)-goal).square().mean(-1)-(fact-goal).square().mean(-1)
                ref_cost=(ref-goal).square().mean(-1)
                signs=(gap-(ref_cost[1:]-ref_cost[:1])).T.sign()
                if mode=='cone_reverse':
                    signs=-signs
            proposed=cone(factual,contrasts,signs)
        else:
            proposed=project(factual,contrasts)
        norm=proposed.norm(dim=-1,keepdim=True)
        if mode in ('scale','cone_scale'):
            proposed=torch.nn.functional.normalize(factual,dim=-1)*norm
        elif mode=='foreign':
            proposed=torch.nn.functional.normalize(project(factual,contrasts.roll(2,0)),dim=-1)*norm
    # This leaves the forward loss and direct reader/target gradients intact.
    return ((middle-middle.detach())*(proposed-factual).detach()).sum()
