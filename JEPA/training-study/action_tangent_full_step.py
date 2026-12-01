"""A matched parameter step on the deployed action encoder using only ordinary logs."""
import json
import sys

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from action_tangent_center import scores
from forecast_rotation import training_data
from method_pilot import HERE, model_for
from protected_response import physical


def run(task):
    ids, z, u = training_data(task, set())
    bank = physical(task, set(ids))
    eye = torch.eye(u.shape[-1] // 5)
    model = model_for(task, len(eye)).eval().requires_grad_(False)
    params = tuple(model.action_encoder.parameters())
    initial = parameters_to_vector(params).detach().clone()
    seeds = [523, 1537, 3929, 6151, 8191, 12007]
    rows = {}
    native = scores(model, bank, eye)
    for seed in seeds:
        rng = torch.Generator().manual_seed(seed)
        ix = torch.randperm(len(ids), generator=rng)[:48]
        t = torch.randint(3, (len(ix),), generator=rng)
        h = z[ix[:, None], t[:, None] + torch.arange(2)]
        a = u[ix,t+1][:,None]
        y = z[ix,t+2]
        vector_to_parameters(initial.clone(), params)
        old = model.action_encoder(u[ix,t][:,None]).detach()
        model.action_encoder.requires_grad_(True)

        def predict(h, old, a):
            return model.predict(h, torch.cat((old, model.action_encoder(a)), 1))[:,-1]

        p = predict(h, old, a)
        directions = {}
        for name in ('ordinary','center','foreign_history','two'):
            err = p - y
            if name in ('center','foreign_history'):
                hp, op = (h, old) if name=='center' else (h.roll(1,0),old.roll(1,0))
                b = predict(hp,op,a.roll(1,0))
                err = err - (b - b.detach())
            loss = err.square().mean()
            if name=='two':
                following = model.action_encoder(u[ix,t+2][:,None]).detach()
                actions = torch.cat((old, model.action_encoder(a), following),1)
                q = model.predict(torch.cat((h,p[:,None]),1),actions)[:,-1]
                loss = .5*(loss + (q-z[ix,t+3]).square().mean())
            g = parameters_to_vector(torch.autograd.grad(loss,params,retain_graph=True)).detach()
            directions[name] = g/g.norm().clamp_min(1e-12)
        model.action_encoder.requires_grad_(False)
        with torch.no_grad():
            # Scale every arm by the same amount. Ordinary predicts a change of roughly
            # 5% of the training residual under a finite-difference linearization.
            reference = .001*float(initial.norm())
            vector_to_parameters(initial-reference*directions['ordinary'],params)
            moved = (predict(h,old,a)-p.detach()).norm().clamp_min(1e-12)
            length = float((.05*reference*(y-p.detach()).norm()/moved).clamp(max=.01*initial.norm()))
            for name, direction in directions.items():
                vector_to_parameters(initial-length*direction,params)
                row = scores(model, bank, eye)
                row['length'] = length
                rows.setdefault(name,[]).append(row)
        vector_to_parameters(initial.clone(),params)
    out = dict(train=ids.tolist(),test=bank[0],seeds=seeds,rows={'native':native,**rows})
    (HERE / f'action-tangent-full-{task}.json').write_text(json.dumps(out, allow_nan=False))
    print(task, {key:round(sum(sum(r['end'])/len(r['end']) for r in vs)/len(vs),6)
                 for key,vs in rows.items()}, flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
