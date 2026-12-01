"""Evaluate the same two-direction ellipse using the batch feature Gram matrix."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def batch_update(delta, features, residual, future_credit):
    # Rows are batch/time positions. Append 1 to absorb the head bias.
    h = features.flatten(0,1)
    h = F.pad(h, (0,1), value=1)
    e = residual.flatten(0,1).double()
    q = torch.zeros_like(residual)
    q[:,1] = future_credit
    q = q.flatten(0,1).double()
    gram = (h @ h.T).double()
    move = (h @ delta.T).double()
    ge, gq = gram @ e, gram @ q
    curvature = (e*ge).sum()
    if curvature <= 1e-20:
        return delta
    alpha = (e*move).sum()/curvature
    beta = (e*gq).sum()/curvature
    images = torch.stack([(move-alpha*ge).flatten(), (gq-beta*ge).flatten()])
    scales = torch.linalg.vector_norm(images,dim=1)
    if scales.min() <= 1e-14:
        return delta
    images /= scales[:,None]
    small = images @ images.T
    if torch.linalg.det(small) <= 1e-12:
        return delta
    a = images @ move.flatten()
    b = images @ q.flatten()
    center, gradient = torch.linalg.solve(small,torch.stack([a,b],1)).T
    dual_norm = torch.dot(b,gradient)
    if dual_norm <= 1e-24:
        return delta
    radius = (torch.dot(a,center).clamp_min(0)/dual_norm).sqrt()
    t1,t2 = (-center-radius*gradient)/scales
    correction = (t2*q-(t1*alpha+t2*beta)*e).to(h.dtype)
    return (1+t1.to(delta.dtype))*delta + correction.T @ h
