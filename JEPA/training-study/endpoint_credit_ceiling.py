"""Fixed-length first-order ceiling using the true outcomes of all remaining actions."""
import json
import sys

import torch

from forecast_rotation import branch
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def run(task):
    ids,h,pre,menu,y,_ = test_sets(task,set())['shared']
    n,k = menu.shape[:2]
    m = model_for(task,menu.shape[-1]//5).eval().requires_grad_(False)
    mid = m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    r = .1*(mid-h[:,2]).double().norm(dim=-1)
    base = branch(m,h,pre,menu,mid).double()
    g = []
    for j in range(k):
        input_state = mid.detach().requires_grad_()
        q = branch(m,h,pre,menu[:,j:j+1],input_state)[:,0]
        g.append(torch.autograd.grad(q,input_state,2*(q-y[:,j])/q.shape[-1])[0].double())
    g = torch.stack(g,1)
    rest = (g.sum(1,keepdim=True)-g)/(k-1)
    best = (r[:,None]*rest.norm(dim=2)).mean(1)
    factual = (r[:,None]*(torch.nn.functional.normalize(g,dim=-1)*rest).sum(-1)).mean(1)
    assert (factual<=best+1e-12).all()
    normalized = torch.nn.functional.normalize(rest,dim=-1)
    scores = {mode:[] for mode in ('factual','oracle')}
    for j in range(k):
        keep = torch.arange(k)!=j
        for mode,vec in [('factual',torch.nn.functional.normalize(g[:,j],dim=-1)),('oracle',normalized[:,j])]:
            end = branch(m,h,pre,menu[:,keep],mid-(r[:,None]*vec).to(mid))
            scores[mode].append((end.double()-y[:,keep]).square().mean((1,2)))
    loss = (base-y).square().mean((1,2)).numpy()
    means = {mode:torch.stack(v).mean(0).numpy() for mode,v in scores.items()}
    out = {'ids':ids,'actions':k,'local_ceiling_recovered_pct':ratios(100*factual.numpy(),best.numpy()),
           'finite_mse_reduction_pct':{mode:ratios(100*(loss-v),loss) for mode,v in means.items()},
           'extra_finite_oracle_gain':ratios(100*(means['factual']-means['oracle']),loss)}
    (HERE/f'endpoint-credit-ceiling-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['local_ceiling_recovered_pct'],out['extra_finite_oracle_gain'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
