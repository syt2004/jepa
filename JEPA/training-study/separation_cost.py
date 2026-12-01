"""Squared future separation lost when a written context moves toward a real context."""
import torch
from torch.nn import functional as F


def separation_loss(predicted, frames, raw_actions, groups, source, permutation=None):
    # The reader's other two history tokens and three standardized action blocks stay factual.
    # Scale actions by their width so every step has the same mean-square dimensional convention.
    with torch.no_grad():
        z = frames.detach()
        state = z[:,2]
        history = z[:,:2].flatten(1)
        action = raw_actions.flatten(1) * (state.shape[1]/raw_actions.shape[-1])**0.5
        fixed = torch.cdist(history,history).square() + torch.cdist(action,action).square()
        factual = fixed + torch.cdist(state,state).square()
        future = state if source=="persistence" else z[:,3]
        if source=="shuffled":
            future = future[permutation]
        price = torch.cdist(future,future).square()/state.shape[-1]
        valid = (groups[:,None]!=groups[None,:]) & (factual>1e-10)
    written = fixed + torch.cdist(predicted,state).square()
    ratio = torch.sqrt(written.clamp_min(1e-12)/factual.clamp_min(1e-12))
    loss = price * F.relu(1-ratio).square()
    return loss.masked_fill(~valid,0).amax(dim=1).mean()
