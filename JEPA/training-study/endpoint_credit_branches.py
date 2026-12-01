"""Test matched-length factual middle updates on unlabelled choices from that same start."""
import json
import sys

import torch

from endpoint_credit import features, ridge_predict
from forecast_rotation import branch, training_data
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def run(task):
    ids, z, u = training_data(task, set())
    starts, past, pre, cmds, end, _ = test_sets(task, set(ids))['shared']
    model = model_for(task, u.shape[-1]//5).eval().requires_grad_(False)
    n, k, _ = cmds.shape
    with torch.no_grad():
        actions = model.action_encoder(u[:,:3])
        p = model.predict(z[:,:2],actions[:,:2])[:,-1]
        train = features(model,torch.cat((z[:,:2],p[:,None]),1),actions)
        residual = model.pred_proj.net[-1](train) - z[:,3]
        mid = model.predict(past[:,:2],model.action_encoder(pre))[:,-1]
        radius = .1*(mid-past[:,2]).norm(dim=-1,keepdim=True)
        base = branch(model,past,pre,cmds,mid)
        teacher = branch(model,past,pre,cmds,past[:,2])
    gen = torch.Generator().manual_seed(871974)
    offset = torch.randint(k,(n,),generator=gen)
    split = torch.randperm(len(train),generator=gen).split(12)
    rows = {kind:{} for kind in ('factual','other')}
    direction_changes = []
    ar = torch.arange(n)
    for j in range(k):
        use = (offset+j)%k
        fit = split[j%(len(train)//12)]
        x,r = train[fit].double(),residual[fit].double()
        penalty = (x-x.mean(0)).square().sum(1).mean().clamp_min(1e-10)
        factual = model.action_encoder(torch.cat((pre,cmds[ar,use][:,None]),1))
        state = mid.detach().requires_grad_()
        query = features(model,torch.cat((past[:,:2],state[:,None]),1),factual)
        pred = model.pred_proj.net[-1](query)
        torch.testing.assert_close(pred,base[ar,use],rtol=1e-3,atol=1e-4)
        label = end[ar,use]
        q = query.detach().double()
        directions = {}
        corrections = {'two':torch.zeros_like(label),'mean':r.mean(0).expand_as(label),
                       'matched':ridge_predict(x,r,q,penalty), 'shuffle':ridge_predict(x.roll(1,0),r,q,penalty),
                       'true_middle':teacher[ar,use]-label}
        for key, correction in corrections.items():
            direction, = torch.autograd.grad(pred,state,pred.detach()-label-correction.to(label),retain_graph=True)
            directions[key] = torch.nn.functional.normalize(direction,dim=-1)
        direction_changes.append((directions['two']*directions['matched']).sum(-1))
        mask = torch.arange(k)[None]!=use[:,None]
        for mode in ('base',*directions):
            with torch.no_grad():
                value = base if mode=='base' else branch(model,past,pre,cmds,mid-radius*directions[mode])
                err = (value.double()-end.double()).square().mean(-1)
                for kind, score in [('factual',err[ar,use]), ('other',err[mask].reshape(n,k-1).mean(1))]:
                    rows[kind].setdefault(mode,[]).append(score)
    out = {'episodes':starts,'factual_actions_per_start':k,
           'cosine_between_updates':torch.stack(direction_changes).mean().item()}
    for kind, data in rows.items():
        mean = {m:torch.stack(v).mean(0).numpy() for m,v in data.items()}
        out[kind] = {m:ratios(100*(v-mean['matched']),mean['base']) for m,v in mean.items()}
    (HERE/f'endpoint-credit-branches-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['other']['two'], flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
