"""Exact finite-population gradient error of a sparsely corrected two-step loss."""
import json
import sys

import torch

from action_moment import collect
from forecast_rotation import training_data
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from repair_transfer_factorial import add_bias


def read(model, h, ac, mid, target):
    state = mid.detach().requires_grad_()
    joined = torch.cat((h[:, :2], state[:, None]), 1)
    feature = add_bias(collect(model, joined, ac)).detach()
    pred = model.predict(joined, ac)[:, -1]
    residual = 2*(pred.detach()-target)/target.shape[-1]
    vjp, = torch.autograd.grad(pred, state, residual)
    return residual.double(), feature, vjp.double()


def norm2(terms):
    # Each parameter matrix is a sum of low-rank terms. Evaluate its Frobenius
    # norm separately per sample without allocating a batch of large matrices.
    total = 0
    for c, (u, x) in enumerate(terms):
        total = total + u.square().sum(1)*x.square().sum(1)
        for v, y in terms[:c]:
            total = total + 2*(u*v).sum(1)*(x*y).sum(1)
    return total.clamp_min(0)


def run(task):
    ids, z, u = training_data(task,set())
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    x = z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    ua = u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    ac = model.action_encoder(ua)
    writer = add_bias(collect(model,x[:,:2],ac[:,:2]))
    mid = model.predict(x[:,:2],ac[:,:2])[:,-1]
    r, hr, gr = read(model,x,ac,mid,x[:,3])
    t, ht, gt = read(model,x,ac,x[:,2],x[:,3])
    delta = 2*(mid-x[:,2]).double()/mid.shape[-1]
    full = [(r,hr),(gr,writer)]
    surrogates = {"zero": [], "teacher": [(t,ht)], "routed": [(t,ht),(gt,writer)],
                  "one_step": [(t,ht),(delta,writer)],
                  "permuted": [(t,ht),(gt.reshape(len(ids),-1,gt.shape[-1]).roll(1,0).reshape_as(gt),writer)]}
    errors = {k:norm2(full+[(-v,h) for v,h in proxy]).reshape(len(ids),-1).mean(1).numpy()
              for k,proxy in surrogates.items()}
    scores = {k:ratios(100*(v-errors["routed"]),v) for k,v in errors.items() if k!="routed"}
    # Independent check with true autograd through both calls of the shared head.
    head = model.pred_proj.net[-1]
    head.requires_grad_(True)
    exact = model.predict(x[:1,:2],ac[:1,:2])[:,-1]
    check = model.predict(torch.cat((x[:1,:2],exact[:,None]),1),ac[:1])[:,-1]
    grad = torch.autograd.grad((check-x[:1,3]).square().mean(),(head.weight,head.bias))
    ref = torch.cat((grad[0],grad[1][:,None]),1).double()
    torch.testing.assert_close(ref,sum(v[0,:,None]*h[0] for v,h in full),rtol=.002,atol=2e-7)
    curve = {}
    at_zero = norm2([(gt,writer)])
    for alpha in (0.,.125,.25,.5,1.):
        if alpha == 0.:
            q, h, dq = t, ht, gt
        elif alpha == 1.:
            q, h, dq = r, hr, gr
        else:
            q, h, dq = read(model,x,ac,x[:,2]+alpha*(mid-x[:,2]),x[:,3])
        actual = [(q,h),(dq,writer)]
        energies = {}
        for mode in ("teacher","routed"):
            v = norm2(actual+[(-v,h) for v,h in surrogates[mode]])
            if alpha == 0.:
                expected = at_zero if mode=="teacher" else torch.zeros_like(at_zero)
                torch.testing.assert_close(v,expected,atol=1e-10,rtol=1e-8)
            energies[mode] = float(v.sum()/norm2(actual).sum())
        curve[str(alpha)] = energies
    result={"ids":ids.tolist(),"relative_variance_gain":scores,"controlled_error_curve":curve,
            "energies":{k:v.tolist() for k,v in errors.items()}}
    (HERE/f"sparse-rollout-credit-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,scores,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
