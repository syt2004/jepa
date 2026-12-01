"""Represent the terminal teacher/rollout mixture by its barycentre and sampled Jensen gap."""
import torch

from sparse_rollout_cached import decode


def loss(model,z,raw,subset,mode):
    n = len(z)
    all_rows = torch.arange(n,device=z.device)
    ac = model.action_encoder(raw)
    prefix,cache = decode(model,z[:,:2],ac[:,:2])
    m,obs = prefix[:,1],z[:,2]
    # Native last prediction has weight 1/3 and the two-step prediction weight 1.
    w = .75
    def endpoint(states,rows):
        pred,_ = decode(model,states[:,None],ac[rows,2:3],2,cache,rows)
        return (pred[:,0]-z[rows,3]).square().mean(1)
    if mode=="choice":
        # Exactly three quarters are predicted. Each example gets only one endpoint.
        selected = torch.zeros(n,dtype=torch.bool,device=z.device)
        selected[subset] = True
        assert len(subset)*4==n*3
        terminal = endpoint(torch.where(selected[:,None],m,obs),all_rows).mean()
    else:
        blend = (1-w)*obs+w*m
        if mode=="blend":
            terminal = endpoint(blend,all_rows).mean()
        elif mode=="gap":
            rows = torch.cat((all_rows,subset,subset))
            vals = endpoint(torch.cat((blend,obs[subset],m[subset])),rows)
            base,lo,hi = vals.split((n,len(subset),len(subset)))
            terminal = base.mean()+((1-w)*lo+w*hi-base[subset]).mean()
        else:
            raise ValueError(mode)
    return (prefix-z[:,1:3]).square().mean()*2/3+terminal*(4/3)
