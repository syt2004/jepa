"""Auxiliary loss. Caller supplies deployment-mode LeWM latents and standardized action blocks."""
import torch

def forecast(model, history, actions):
    action_codes=model.action_encoder(actions)
    z=history
    for n in range(history.shape[1],actions.shape[1]+1):
        nxt=model.predict(z[:,-3:],action_codes[:,max(n-3,0):n])[:,-1:]
        z=torch.cat((z,nxt),dim=1)
    return z[:,-1]

def witness_loss(model, history, actions, observed_goal, donor_plans):
    """For a one-frame anchor. donor_plans: [batch,4,5,action_dim]."""
    if model.training: raise ValueError('Use deterministic eval-mode predictor for the auxiliary branch.')
    p=forecast(model,history,actions)
    residual=p-observed_goal.detach()
    batch,k,steps,dim=donor_plans.shape
    with torch.no_grad():
        perturbed=actions[:,None]+.02*(donor_plans-actions[:,None])
        h=history.detach()[:,None].expand(-1,k,-1,-1).reshape(batch*k,*history.shape[1:])
        delta=forecast(model,h,perturbed.reshape(batch*k,steps,dim)).reshape(batch,k,-1)-p.detach()[:,None]
        u,s,_=torch.linalg.svd(delta.float().transpose(1,2),full_matrices=False)
        u=u*(s>torch.maximum(s[:,:1]*1e-4,torch.full_like(s[:,:1],1e-6)))[:,None,:]
    tangent=(u.transpose(1,2)@residual.float()[:,:,None]).squeeze(-1)
    return residual.square().mean()+tangent.square().sum(-1).mean()/residual.size(-1)
