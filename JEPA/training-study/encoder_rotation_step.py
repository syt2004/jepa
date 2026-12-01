"""Measure whether removing an encoder step's rigid output motion helps a LeWM predictor."""
import copy
import json
import sys

import numpy as np
import torch

from channel_reference import prepare
from method_pilot import HERE, SEEDS, model_for
from prefix_news_probe import ratios
from protected_pixels import images, SIGReg


def rotation(new,old):
    x = new.flatten(0,-2).double()
    y = old.flatten(0,-2).double()
    eye = torch.eye(x.shape[-1],dtype=x.dtype,device=x.device)
    # One mean-axis energy worth of isotropic weight resolves rotations in unobserved directions.
    lam = y.square().sum()/y.shape[-1]
    left,_,right = torch.linalg.svd(x.T@y+lam*eye)
    sign = torch.linalg.det(left@right).sign()
    left[:,-1] *= sign
    q = left@right
    torch.testing.assert_close(q.T@q,eye,atol=1e-10,rtol=1e-10)
    assert (x@q-y).square().sum() <= (x-y).square().sum()+1e-10
    return q


def encode(model,pixels):
    flat = pixels.flatten(0,1)
    blocks = []
    for batch in flat.split(12):
        cls = model.encoder(images(batch[:,None])[:,0],interpolate_pos_encoding=True).last_hidden_state[:,0]
        blocks.append(model.projector(cls))
    return torch.cat(blocks).reshape(*pixels.shape[:2],-1)


def losses(model,z,a):
    one = model.predict(z[:,:3],a[:,:3])
    ctx = torch.cat((z[:,:2],one[:,1:2]),1)
    two = model.predict(ctx,a[:,:3])[:,-1]
    return [(one-z[:,1:4]).double().square().mean((1,2)).detach().numpy(),
            (two-z[:,3]).double().square().mean(1).detach().numpy()]


def run(task):
    px,u,ids,_,_ = prepare(task)
    x = px[:,:4]
    model = model_for(task,u.shape[-1]//5).eval()
    reg = SIGReg(num_proj=128)
    initial = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        old = encode(model,x)
        acts = model.action_encoder(u[:,:3])
        before = losses(model,old[64:],acts[64:])
    records = []
    for seed in SEEDS:
        model.load_state_dict(initial)
        model.requires_grad_(True)
        model.eval()
        ix = torch.randperm(64,generator=torch.Generator().manual_seed(seed))[:12]
        opt = torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.001)
        z = encode(model,x[ix])
        pred = model.predict(z[:,:3],model.action_encoder(u[ix,:3]))
        torch.manual_seed(seed)
        objective = (pred-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        del objective,opt,z,pred
        with torch.no_grad():
            new = encode(model,x)
            q = rotation(new[ix],old[ix])
            held = new[64:].double()
            base = old[64:].double()
            rotated = held@q
            # A common orthogonal transformation preserves all true-frame distances.
            torch.testing.assert_close(torch.pdist(held.flatten(0,1)),torch.pdist(rotated.flatten(0,1)))
            axes = torch.randperm(q.shape[0],generator=torch.Generator().manual_seed(739))
            placebo = q[axes][:,axes]
            row = {'fit_ids':ids[ix].tolist(),'mse':{},'native':before,
                   'drift':{k:(v-base).square().mean((1,2)).tolist() for k,v in
                            [('raw',held),('aligned',rotated),('opposite',held@q.T),('shuffled',held@placebo)]}}
            for version in ('updated','old'):
                if version=='old':
                    model.load_state_dict(initial)
                a = model.action_encoder(u[64:,:3])
                for name,coord in [('raw',held),('aligned',rotated),('opposite',held@q.T),
                                   ('shuffled',held@placebo),('old_frame',base)]:
                    row['mse'][version+'_'+name] = [v.tolist() for v in losses(model,coord.float(),a)]
            row['native'] = [v.tolist() for v in before]
            records.append(row)
    avg = lambda xs:np.mean(xs,0)
    dr = {k:avg([r['drift'][k] for r in records]) for k in records[0]['drift']}
    out = {'held_ids':ids[64:].tolist(),'seeds':list(SEEDS),'records':records,
           'drift_saved_pct':{k:ratios(100*(dr['raw']-v),dr['raw']) for k,v in dr.items()},'error_saved_pct':{}}
    for ver in ('updated','old'):
        vals = {k:avg([r['mse'][ver+'_'+k] for r in records]) for k in ('raw','aligned','opposite','shuffled','old_frame')}
        out['error_saved_pct'][ver] = {k:[ratios(100*(vals['raw'][j]-v[j]),before[j]) for j in (0,1)] for k,v in vals.items()}
    (HERE/f'encoder-rotation-step-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['drift_saved_pct']['aligned'],out['error_saved_pct']['updated']['aligned'][1],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
