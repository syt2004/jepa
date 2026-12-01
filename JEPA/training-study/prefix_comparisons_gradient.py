"""Decompose the ordinary output gradient into range, scale and orientation on real logs."""
import json
import sys

import torch

from forecast_rotation import training_data
from method_pilot import HERE,model_for
from prefix_comparisons import equivalent,predict_three,turn_loss


def measure(p,y):
    p = p.detach().double().requires_grad_()
    y = y.double()
    exact = equivalent(p,y,"exact")[0]
    g = torch.autograd.grad(turn_loss(p,y),p)[0]*p.numel()/2
    # The turn gradient equals the angular part of P-Y multiplied by ||P||/||Y||.
    # Compute squared projections directly on the actual gradient to avoid an unstable center.
    err = p.detach()-y
    normal = exact-y
    projected = err-normal
    axes = (1,2)
    tang = (projected*g).sum(axes).square()/g.square().sum(axes).clamp_min(1e-30)
    all_energy = err.square().sum(axes)
    normal_energy = normal.square().sum(axes)
    radial = all_energy-normal_energy-tang
    assert torch.all(radial >= -1e-8*all_energy.clamp_min(1e-15))
    _,scale = equivalent(p,y)
    return dict(total=all_energy.tolist(), normal=normal_energy.tolist(), radial=radial.tolist(),
                tangent=tang.tolist(),zero=(scale==0).tolist())


def verification():
    torch.manual_seed(296)
    y = torch.randn(5,3,12,dtype=torch.double)
    p = torch.randn_like(y).requires_grad_()
    site = y-y.mean(1,keepdim=True)
    rhs = site.square().sum(-1)/2
    center = y.mean(1,keepdim=True)+(torch.linalg.pinv(site)@(rhs-rhs.mean(1,keepdim=True)).unsqueeze(-1)).mT
    shift = equivalent(p,y,"exact")[0]-y
    v = p.detach()-center-shift
    grad = torch.autograd.grad(turn_loss(p,y),p)[0]
    relative = (grad*v).sum((1,2)).abs()/(v.flatten(1).norm(dim=1)*grad.flatten(1).norm(dim=1))
    assert relative.max()<1e-10
    # Exact antiparallel input is a stationary maximum of the angular objective.
    bad = (2*center-y).detach().requires_grad_()
    contracted,scale = equivalent(bad,y)
    assert (scale==0).all()
    torch.testing.assert_close(contracted,center.expand_as(y))
    assert torch.autograd.grad(turn_loss(bad,y),bad)[0].abs().max()<1e-10
    return relative.max().item()


def run(task):
    base = json.loads((HERE/f"prefix-comparisons-{task}.json").read_bytes())
    ids,z,u = training_data(task,set(base["held"]))
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    # One fixed window per disjoint episode.
    with torch.no_grad():
        pred = torch.cat([predict_three(model,x[:,:4],a[:,:3]) for x,a in zip(z.split(32),u.split(32))])
    result=measure(pred,z[:,1:4])
    result.update(episodes=ids.tolist(),tangency_check=verification())
    (HERE/f"prefix-gradient-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
