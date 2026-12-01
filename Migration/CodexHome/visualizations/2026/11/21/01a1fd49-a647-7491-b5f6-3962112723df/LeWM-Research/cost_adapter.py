"""Inference-only CEM cost module. Returns exact costs for pilots/shortlist and infinity elsewhere."""
import torch
from torch import nn
from learn import select,PILOTS,SHORT


def terminal(model,hist,acts):
    b=len(acts)
    z=hist[None].expand(b,-1,-1)
    enc=model.action_encoder(acts)
    for stop in range(len(hist),acts.size(1)+1):
        nxt=model.predict(z[:,-3:],enc[:,max(0,stop-3):stop])[:,-1:]
        z=torch.cat([z,nxt],1)
    return z[:,-1]


class PilotCEMCost(nn.Module):
    def __init__(self,world,features):
        super().__init__()
        self.world=world
        self.features=features

    @torch.inference_mode()
    def get_cost(self,info_dict,action_candidates):
        # The public solver repeats identical pixel histories and goals across samples.
        device=next(self.world.parameters()).device
        a=action_candidates.to(device)
        frames=info_dict['pixels'][:,0].to(device)
        goals=info_dict['goal'][:,0,-1:].to(device)
        histories=self.world.encode({'pixels':frames})['emb']
        goal_codes=self.world.encode({'pixels':goals})['emb'][:,-1]
        result=torch.full(a.shape[:2],float('inf'),device=device,dtype=histories.dtype)
        for b,(hist,g) in enumerate(zip(histories,goal_codes)):
            plans=a[b]
            if len(plans)<=PILOTS+SHORT or plans.size(1)!=5 or len(hist)!=1 or len(plans)!=300:
                result[b]=(terminal(self.world,hist,plans)-g).square().sum(-1)
                continue
            pilots=terminal(self.world,hist,plans[:PILOTS])
            keep=select(self.features,plans,hist[-1],pilots,g)
            result[b,:PILOTS]=(pilots-g).square().sum(-1)
            result[b,keep]=(terminal(self.world,hist,plans[keep])-g).square().sum(-1)
        return result
