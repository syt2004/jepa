"""Fit one shared endpoint displacement in just the directions visible to a planner."""
import torch


def projected_center(x, p, residual, tr, cal, test_features, shuffled=False):
    center = x[tr].mean(0)
    def design(v):
        q = v - center
        return torch.cat([q, torch.ones_like(q[:, :1])], 1)
    design_fit = design(x[tr])
    diff = p - p.mean(1, keepdim=True)
    directions = diff[tr]
    if shuffled:
        directions = directions.roll(1, 0)
    n, k, d = directions.shape
    v = directions.reshape(n*k, d)
    # Inner product between the two rank-one features x_i d_ij^T.
    gram = (design_fit @ design_fit.T).repeat_interleave(k, 0).repeat_interleave(k, 1) * (v @ v.T)
    values, vectors = torch.linalg.eigh(gram)
    labels = (directions * residual[tr, None]).sum(-1).flatten()
    rhs = vectors.T @ labels
    target = (diff[cal] * residual[cal, None]).sum(-1)
    best = None
    for reg in (.001, .01, .1, 1., 10.):
        alpha = vectors @ (rhs / (values.clamp_min(0) + reg*gram.diag().mean().clamp_min(1e-15)))
        weights = design_fit.T @ ((alpha.reshape(n,k,1)*directions).sum(1))
        projected = (diff[cal] * (design(x[cal])@weights)[:,None]).sum(-1)
        gain = ((target*projected).sum()/projected.square().sum().clamp_min(1e-15)).clamp(0,1)
        loss = float((target-gain*projected).square().mean())
        if best is None or loss < best[0]:
            best = loss, gain*weights
    return [design(q)@best[1] for q in test_features]
