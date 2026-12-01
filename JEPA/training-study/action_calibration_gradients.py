"""Compare both past-action gradient paths on exactly the same factual endpoints."""
import json
import sys

import torch

from action_calibration_paths import apply_map, read, rotation
from forecast_rotation import training_data
from method_pilot import HERE,model_for


def run(task,full_encoder=False):
    ids,z,u=training_data(task,set())
    d=u.shape[-1]//5
    model=model_for(task,d).eval().requires_grad_(False)
    ac=model.action_encoder(u)
    out={}
    for deg in (0,30):
        q=rotation(d,deg)
        rows=[]
        for ix in torch.randperm(len(ids),generator=torch.Generator().manual_seed(2651)).split(16):
            grads={}
            for mode in ('ordinary','cut_replay','cut_state'):
                matrix=torch.eye(d).requires_grad_(not full_encoder)
                if full_encoder:
                    model.action_encoder.requires_grad_(True)
                params=tuple(model.action_encoder.parameters()) if full_encoder else (matrix,)
                _,end=read(model,z[ix,:2],ac[ix,:1],apply_map(u[ix,1:2],q@matrix),ac[ix,2:3],mode)
                partials=torch.autograd.grad((end-z[ix,3]).square().mean(),params)
                grads[mode]=torch.cat([v.flatten() for v in partials]).double().reshape(1,-1) if full_encoder else partials[0].double()
            via=grads['cut_replay']
            direct=grads['cut_state']
            torch.testing.assert_close(via+direct,grads['ordinary'],atol=3e-7,rtol=2e-5)
            rows.append(torch.stack((via,direct)))
        a,b=torch.stack(rows).unbind(1)
        energy=(a.square()+b.square()).sum()
        gain=lambda g:float(-(g*(q.T-torch.eye(d))).sum())
        out[deg]={'batches':len(rows),'direct_pct_of_separate_gradient_energy':float(100*b.square().sum()/energy),
                  'cross_pct_of_separate_gradient_energy':float(200*(a*b).sum()/energy),
                  'batches_with_negative_dot':int(((a*b).sum((-2,-1))<0).sum())}
        if not full_encoder:
            out[deg]['toward_known_fix']={'via_middle':gain(a),'via_replay':gain(b),'both':gain(a+b)}
    stem='action-encoder-path-gradients' if full_encoder else 'action-calibration-gradients'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out[30],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in (name for name in sys.argv[1:] if name!='--full'):
        run(task,'--full' in sys.argv)
