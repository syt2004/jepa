"""Subtract the successor-loss tangent at the observed middle; blind-score other actions."""
import json
import torch
from torch.nn.functional import normalize

from action_gradient_transfer import gradients, summarize
from method_pilot import HERE, model_for
from trace_offset import test_sets


def read(model, h, u, p):
    return model.predict(torch.cat((h,p[:,None]),1),u)[:,-1]


def run(task):
    grids = test_sets(task,set())
    m = model_for(task,grids['natural'][3].shape[-1]//5).eval().requires_grad_(False)
    out = {}
    for tag,(ids,h,prefix,opts,y,_) in grids.items():
        with torch.no_grad():
            p = m.predict(h[:,:2],m.action_encoder(prefix))[:,-1]
        n,k,d = y.shape
        z = h[:,2]
        e = (p-z).double()[:,None]
        g, proxy = gradients(m,h,prefix,opts,p,y)
        at_truth,_ = gradients(m,h,prefix,opts,z,y)
        others = (g.sum(1,keepdim=True)-g)/(k-1)
        foreign = normalize(at_truth.roll(1,0),dim=2)*at_truth.norm(dim=2,keepdim=True)
        methods = dict(ordinary=e+g, observed=e.expand_as(g), anchored=e+g-at_truth,
                       transported=e+proxy, wrong=e+g-foreign)
        # Every start receives a step of the same length across methods.
        delta = {key:-.05*e.norm(dim=2,keepdim=True)*normalize(msg,dim=2) for key,msg in methods.items()}
        joint = e+others
        scores = {}
        for key,v in delta.items():
            scores[key] = ((-v*joint).sum(2).mean(1), (-v*others).sum(2).mean(1))
        norms = (.05*e.norm(dim=2)*joint.norm(dim=2)).mean(1)
        denom_next = (.05*e.norm(dim=2)*others.norm(dim=2)).mean(1)
        fo = {ref:{mth:{'joint':summarize(v[0]-scores[ref][0],norms),
                        'next':summarize(v[1]-scores[ref][1],denom_next)} for mth,v in scores.items()}
              for ref in ('ordinary','observed','transported','wrong')}
        # Only the first action provides a factual successor. score exclusively on the remaining actions.
        with torch.no_grad():
            pre = h[:,:2].repeat_interleave(k-1,0)
            u = torch.cat((prefix.repeat_interleave(k-1,0),opts[:,1:].reshape(-1,1,opts.shape[-1])),1)
            enc = m.action_encoder(u)
            def losses(mid):
                v = mid.repeat_interleave(k-1,0)
                q = torch.cat([read(m,pre[ix],enc[ix],v[ix]) for ix in torch.arange(len(v)).split(48)])
                next_loss = (q.reshape(n,k-1,d).double()-y[:,1:].double()).square().mean((1,2))
                return (next_loss+(mid.double()-z.double()).square().mean(1),next_loss)
            exact = {key:losses((p.double()+v[:,0]).float()) for key,v in delta.items()}
            fd = {ref:{mth:{key:summarize(exact[ref][j]-v[j],exact[ref][j])
                            for j,key in enumerate(('joint','next'))} for mth,v in exact.items()}
                  for ref in ('ordinary','observed','transported','wrong')}
        out[tag] = dict(n=n,k=k,fo=fo,finite=fd)
    (HERE/f'middle-gradient-remainder-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,{k:v['anchored']['next'] for k,v in out['natural']['finite'].items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in ('cube','reacher','pusht','tworooms'):
        run(name)
