"""Compare cost-gap preservation with improvements on genuinely unexecuted continuations."""
import json
import sys

import numpy as np
import torch
from method_pilot import HERE,model_for
from shared_goal_gradient import project,cone
from witness_switch import pair_metrics


def study(task,stem):
    with np.load(HERE/f'{stem}-{task}.npz') as file:
        ids=file['ids'].tolist()
        pre,act,options,y=[torch.from_numpy(file[k]) for k in ('pre','prefix','branches','end')]
        dist=file['dist']
    n,k,d=y.shape
    m=model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
    h=pre[:,:-1][:,-3:]
    mid=m.predict(h,m.action_encoder(act[:,-h.shape[1]:]))[:,-1]
    history=h[:,-2:].repeat_interleave(k,0)
    ac=m.action_encoder(torch.cat((act[:,-2:].repeat_interleave(k,0),options.flatten(0,1)[:,None]),1))
    def read(individual):
        states=torch.cat((history,individual.reshape(n*k,1,d)),1)
        return torch.cat([m.predict(v,a)[:,-1] for v,a in zip(states.split(64),ac.split(64))]).reshape(n,k,d)
    point=mid[:,None].repeat(1,k,1).requires_grad_()
    pred=read(point)
    ref=y[:,:1]
    cost=(pred-ref).square().sum(-1)
    g,=torch.autograd.grad(cost.sum(),point,retain_graph=True)
    true,=torch.autograd.grad((pred-y).square().sum(),point)
    factual=g[:,0]
    torch.testing.assert_close(factual,true[:,0])
    teacher=read(pre[:,-1:, :].expand(-1,k,-1))
    teacher_cost=(teacher-ref).square().sum(-1)
    gap_error=(cost-cost[:,:1]-teacher_cost+teacher_cost[:,:1]).detach()
    # Use three candidates as constraints and reserve the others for testing.
    # Rotate through all alternative indices to remove a fixed-menu order effect.
    result={}
    for i in range(k-1):
        idx=(torch.arange(k-1)+i)%(k-1)+1
        fit,held=idx[:3],idx[3:]
        contrasts=g[:,fit]-factual[:,None]
        shared=project(factual,contrasts)
        supported=cone(factual,contrasts,gap_error[:,fit].sign())
        reverse=cone(factual,contrasts,-gap_error[:,fit].sign())
        # The finite step budget depends on the measured middle error. It is
        # a controlled perturbation, not an available inference-time oracle.
        size=.1*(mid-pre[:,-1]).norm(dim=-1,keepdim=True)
        fraction=shared.norm(dim=-1,keepdim=True)/factual.norm(dim=-1,keepdim=True).clamp_min(1e-15)
        size=size*fraction
        row={}
        for mode,vector in [('equal',shared),('ordinary',factual),('foreign',project(factual,contrasts.roll(1,0))),
                            ('stop',torch.zeros_like(shared)),('true_held',true[:,held].mean(1)),
                            ('cone',supported),('reverse',reverse)]:
            step=torch.nn.functional.normalize(vector,dim=-1)*size
            new=read((mid-step)[:,None].expand(-1,k,-1))
            new_cost=(new-ref).square().sum(-1)
            change=(new_cost-cost.detach())
            gap=change[:,1:]-change[:,:1]
            differential=((g*step[:,None]).sum(-1))
            out=dict(held_mse=(new[:,held]-y[:,held]).square().mean((1,2)),
                     fit_mse=(new[:,fit]-y[:,fit]).square().mean((1,2)),
                     factual_mse=(new[:,0]-y[:,0]).square().mean(-1),
                     fit_gap=gap[:,fit-1].square().mean(1),held_gap=gap[:,held-1].square().mean(1),
                     fit_derivative=(differential[:,fit]-differential[:,:1]).square().mean(1),
                     held_derivative=(differential[:,held]-differential[:,:1]).square().mean(1),
                     norm=step.norm(dim=-1),fraction=fraction[:,0],
                     relative_edit=(vector-factual).norm(dim=-1)/factual.norm(dim=-1).clamp_min(1e-15),
                     violates=((contrasts@factual.unsqueeze(-1)).squeeze(-1)*gap_error[:,fit]<0).any(1).float())
            row[mode]={key:v.detach().tolist() for key,v in out.items()}
            for key,group in [('fit',fit),('held',held)]:
                row[mode][key+'_reference_error']=(gap[:,group-1]+gap_error[:,group]).square().mean(1).detach().tolist()
            outcome_cost=(new[:,1:,None].double()-y[:,None,1:].double()).square().mean(-1)
            row[mode]['physical']=pair_metrics(outcome_cost.detach().numpy(),dist[:,1:,1:])
        result[str(i)]=row
    return dict(ids=ids,k=k,rotations=result)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        a='aligned-natural' if task=='reacher' else 'choice-branches'
        b='aligned-actions-primary' if task=='reacher' else 'shared-actions-primary'
        result={'varied':study(task,a),'shared':study(task,b)}
        (HERE/f'shared-goal-intervention-{task}.json').write_text(json.dumps(result,allow_nan=False))
        print(task,flush=True)
