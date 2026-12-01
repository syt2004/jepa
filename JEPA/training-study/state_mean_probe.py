"""Check the predictor's per-token shift symmetry and the physical cost of its invisible coordinate."""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


def rank(x,y,phys):
    return pair_metrics((x[:,:,None]-y[:,None]).square().mean(-1).numpy(),phys)


@torch.no_grad()
def run(task):
    ids,z,u = training_data(task,set())
    panels = test_sets(task,set())
    panels['twelve'] = native_bank(task)
    assert all(set(ids).isdisjoint(panel[0]) for panel in panels.values())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    h = z[:,:3]
    a = m.action_encoder(u[:,:3])
    p = m.predict(h,a)
    rng = torch.Generator().manual_seed(71321)
    noise = torch.randn((*h.shape[:2],1),generator=rng)*h.std()
    directions = torch.nn.functional.normalize(torch.randn((24,h.shape[-1]),generator=rng),dim=-1)
    scale = h.shape[-1]**.5
    shift = m.predict(h+noise,a)-p
    other = m.predict(h+noise*directions[0]*scale,a)-p
    relative = float(shift.norm()/other.norm())
    assert relative < 1e-3
    e = p-z[:,1:4]
    per = lambda v:v.flatten(1).mean(1).numpy()
    raw_var = (z-z.mean((0,1))).square()
    d = torch.ones_like(directions[:1])/scale
    out = {'shift_over_random_response':relative,'latent_width':h.shape[-1],
           'image_axis_variance_pct':float(100*((z-z.mean((0,1)))@d.T).square().sum()/raw_var.sum()),
           'prediction_axis_mse_pct':ratios(100*per(e.mean(-1,keepdim=True).square()),per(e.square())),
           'panels':{}}
    for tag,(held,history,prev,options,end,phys) in panels.items():
        pred = rollout(m,history,prev,options).double()
        y = end.double()
        origin = rank(pred,y,phys)
        rows = {'original':[origin],'centered':[rank(pred-pred.mean(-1,keepdim=True),y-y.mean(-1,keepdim=True),phys)]}
        rows['random'] = [rank(pred-(pred@v)[:,:,None]*v,y-(y@v)[:,:,None]*v,phys) for v in directions.double()]
        # Bootstrap treats the 24 control axes as directions tested on the same starts.
        rows['original'] *= len(directions)
        rows['centered'] *= len(directions)
        err = pred-y
        action = y-y.mean(1,keepdim=True)
        out['panels'][tag] = {'ids':held,
            'action_contrast_axis_pct':ratios(100*per(action.mean(-1,keepdim=True).square()),per(action.square())),
            'raw_error_axis_pct':ratios(100*per(err.mean(-1,keepdim=True).square()),per(err.square())),
            'physical':{k:summarize(rows,k)['centered'] for k in ('original','random')}}
    (HERE/f'state-mean-probe-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,relative,out['image_axis_variance_pct'],out['panels']['shared']['physical'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
