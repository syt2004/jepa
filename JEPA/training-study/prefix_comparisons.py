"""Supervise three rollout prefixes by their pairwise distances to arbitrary goals."""
import json
import sys

import numpy as np
import torch

from action_interaction import shared
from forecast_rotation import branch, training_data
from method_pilot import HERE, model_for
from spatial_current import scoring


@torch.no_grad()
def equivalent(predicted, observed, mode="equivalent"):
    """Euclidean projection onto the closure of oriented-equivalent triples."""
    p, y = predicted.double(), observed.double()
    site = y - y.mean(1, keepdim=True)
    u, s, vt = torch.linalg.svd(site, full_matrices=False)
    active = s > 1e-7 * s[:, :1]
    err = p-y
    mean = err.mean(1, keepdim=True)
    normal = mean - (((mean @ vt.mT) * active[:, None]) @ vt)
    if mode == "translate":
        return (y+mean).to(predicted), None
    if mode == "exact":
        return (y+normal).to(predicted), None
    rhs = site.square().sum(-1) / 2
    rhs = rhs - rhs.mean(1, keepdim=True)
    coeff = (u.mT @ rhs.unsqueeze(-1)).squeeze(-1)
    center = ((coeff / s.clamp_min(1e-20) * active)[:, None] @ vt)
    radial = site-center
    denom = radial.square().sum((1, 2))
    beta = ((err-normal)*radial).sum((1, 2)) / denom.clamp_min(1e-20)
    # Noncospherical collinear sites only admit scale one.
    consistent = (coeff * ~active).norm(dim=1) <= 1e-7 * rhs.norm(dim=1).clamp_min(1e-12)
    scale = torch.where(consistent & (denom>1e-20), (1+beta).clamp_min(0), 1.)
    out = y + normal + (scale-1)[:, None, None]*radial
    return out.to(predicted), scale


def turn_loss(predicted, observed):
    """Rotate the centered triple toward the witnessed comparison ray at fixed first-order radius."""
    # Project at fixed scale to recover the removable common normal displacement.
    # The center lies in the observed affine span, so its estimate is independent of predictions.
    y = observed.detach().double()
    p = predicted.double()
    site = y-y.mean(1,keepdim=True)
    u,s,vt = torch.linalg.svd(site,full_matrices=False)
    active = s>1e-7*s[:,:1]
    rhs = site.square().sum(-1)/2
    rhs = rhs-rhs.mean(1,keepdim=True)
    coeff = (u.mT@rhs.unsqueeze(-1)).squeeze(-1)
    offset = ((coeff/s.clamp_min(1e-20)*active)[:,None]@vt)
    center = y.mean(1,keepdim=True)+offset
    mean = (p-y).mean(1,keepdim=True)
    normal = mean-((mean@vt.mT)*active[:,None])@vt
    v = (p-center-normal).flatten(1)
    target = (y-center).flatten(1)
    norm = v.norm(dim=1,keepdim=True)
    y_norm = target.norm(dim=1,keepdim=True)
    # The squared unit-vector difference is numerically stable near parallelism.
    diff = v/norm.clamp_min(1e-14)-target/y_norm.clamp_min(1e-14)
    loss = norm.detach().flatten().square()*diff.square().mean(1)
    consistent = (coeff*~active).norm(dim=1)<=1e-7*rhs.norm(dim=1).clamp_min(1e-12)
    valid = consistent & (y_norm.flatten()>1e-14) & (norm.flatten()>1e-14)
    fallback = (p-y-normal).square().mean((1,2))
    return torch.where(valid,loss,fallback).mean().to(predicted)


def algebra():
    gen = torch.Generator().manual_seed(831)
    y = torch.randn(20, 3, 8, dtype=torch.double, generator=gen)
    y[0] = 2
    y[1, 2] = y[1, 1]
    y[2, 2] = 2*y[2, 1]-y[2, 0]
    p = 1.2*torch.randn(y.shape, dtype=y.dtype, generator=gen)
    p[3] = -4*y[3]
    g = torch.randn(20, 7, 8, dtype=y.dtype, generator=gen)
    q, scale = equivalent(p, y)
    def gaps(x):
        c = (x[:, :, None]-g[:, None]).square().sum(-1)
        return c[:, 1:]-c[:, :1]
    torch.testing.assert_close(gaps(q), scale[:, None, None]*gaps(y), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(equivalent(q, y)[0], q, atol=1e-9, rtol=1e-9)
    exact = equivalent(p, y, "exact")[0]
    assert torch.all((p-q).square().sum((1,2)) <= (p-exact).square().sum((1,2))+1e-9)
    return float((gaps(q)-scale[:, None, None]*gaps(y)).abs().max())


def report(pred, y, dist):
    c = (pred.double()[:, :, None]-y.double()[:, None]).square().mean(-1).numpy()
    return scoring(c, dist)


@torch.no_grad()
def intervention(task, model, panel):
    ids, h, pre, actions, y, dist = panel
    m = model.predict(h[:, :2], model.action_encoder(pre))[:, -1]
    q = branch(model,h,pre,actions,m)
    k = q.shape[1]
    rng = np.random.default_rng(12178)
    # Exactly four disjoint witness pairs, independent of outcomes. Score the six untouched actions.
    pairs = rng.permutation(k).reshape(-1,2)
    rows = {}
    scales = []
    for a,b in pairs:
        pred = torch.stack((m,q[:,a],q[:,b]),1)
        true = torch.stack((h[:,2].double(),y[:,a],y[:,b]),1)
        target, scale = equivalent(pred, true)
        scales.extend(scale.tolist())
        step = target[:,0]-m
        toward = h[:,2]-m
        radius = torch.minimum(step.norm(dim=1), .5*toward.norm(dim=1))[:,None]
        moved = lambda v: m + radius*torch.nn.functional.normalize(v,dim=1)
        keep = [j for j in range(k) if j not in (a,b)]
        for name, pos in (("native",m),("true_mid",h[:,2]),("toward",moved(toward)),
                          ("equivalent",moved(step)),("wrong_start",moved(step.roll(1,0)))):
            endpoint = branch(model,h,pre,actions[:,keep],pos)
            rows.setdefault(name,[]).append(report(endpoint,y[:,keep],dist[:,keep][:,:,keep]))
    grouped = {name: {key: np.sum([r[key] for r in rs],axis=0).tolist() for key in ("correct","count")}
               for name,rs in rows.items()}
    return dict(ids=ids, rows=grouped, zero_scale_fraction=float(np.mean(np.array(scales)==0)))


def predict_three(model, z, raw):
    act = model.action_encoder(raw)
    history = z[:, :1]
    for j in range(3):
        pred = model.predict(history,act[:,:j+1])[:, -1:]
        history = torch.cat((history,pred),1)
    return history[:,1:]


def run(task):
    panel = shared(task)
    ids,h,pre,actions,y,dist = panel
    model = model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
    source, z, u = training_data(task,set(ids))
    rng = np.random.default_rng(729)
    batch = rng.permutation(len(source))[:64]
    base = intervention(task,model,panel)
    head = model.pred_proj.net[-1].requires_grad_(True)
    initial = [p.detach().clone() for p in head.parameters()]
    rows = {}
    for seed in (1769,3517,7121):
        for mode in ("ordinary","translate","exact","equivalent"):
            with torch.no_grad():
                for p,v in zip(head.parameters(),initial):
                    p.copy_(v)
            opt = torch.optim.AdamW(head.parameters(),lr=2e-5,weight_decay=.001)
            gen = torch.Generator().manual_seed(seed)
            scales = []
            for _ in range(24):
                ix = torch.as_tensor(batch)[torch.randperm(len(batch),generator=gen)[:16]]
                ti = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                truth, raw = z[ix[:,None],ti], u[ix[:,None],ti[:,:3]]
                observed = truth[:,1:]
                factual = model.predict(truth[:,:3],model.action_encoder(raw))
                pred = predict_three(model,truth,raw)
                target = observed
                if mode!="ordinary":
                    target, scale = equivalent(pred, observed, mode)
                    if scale is not None:
                        scales.append((scale==0).double().mean().item())
                loss = (factual-observed).square().mean() + (pred-target).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                m = model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
                q = branch(model,h,pre,actions,m)
                r = report(q,y,dist)
                r["zero_scale_fraction"] = float(np.mean(scales)) if scales else None
                rows.setdefault(mode,[]).append(r)
    record = dict(train=source[batch].tolist(),held=ids,seeds=[1769,3517,7121],steps=24,
                  oracle=base,rows=rows,algebra_error=algebra())
    (HERE/f"prefix-comparisons-{task}.json").write_text(json.dumps(record,allow_nan=False))
    print(task, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
