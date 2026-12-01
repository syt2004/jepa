"""Two-step endpoint supervision from the change in preference between two observed goals."""
import torch
from torch.nn import functional as F


def segment_loss(endpoint, target, origin, mode):
    error = endpoint - target
    if mode == "two":
        return error.square().mean()
    with torch.no_grad():
        delta = target - origin
        size = delta.norm(dim=-1, keepdim=True)
        if mode in ("shuffle","goals_shuffle"):
            delta = size * F.normalize(delta.roll(1, 0), dim=-1, eps=1e-12)
        if mode in ("goals","goals_shuffle","quartic"):
            # Predictions at the actual endpoint have zero cost to itself and known cost to the origin.
            # Differentiate the sum of squared errors in those two planner queries.
            if mode=="quartic":
                delta=torch.zeros_like(delta)
            at_goal=error.detach().square().sum(dim=-1,keepdim=True)
            at_origin=at_goal+2*(error.detach()*delta).sum(dim=-1,keepdim=True)
            credit=at_goal*error.detach()+at_origin*(error.detach()+delta)
        elif mode == "size":
            credit = error.detach() * size.square()
        elif mode in ("segment", "shuffle"):
            credit = (error.detach() * delta).sum(dim=-1, keepdim=True) * delta
        else:
            raise ValueError(mode)
        # All rules assign the same endpoint-gradient budget as full two-step MSE.
        scale = error.detach().norm() / credit.norm().clamp_min(1e-20)
    return (error * (2 * scale * credit)).mean()
