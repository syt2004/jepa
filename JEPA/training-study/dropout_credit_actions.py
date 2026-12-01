"""Use common random masks to measure only the part of input credit that changes with the action."""
import json
import sys

import torch

from dropout_temporal_credit import credit
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def run(task):
    ids,h,pre,actions,y,_ = test_sets(task,set())['shared']
    model = model_for(task,pre.shape[-1]//5).eval().requires_grad_(False)
    with torch.no_grad():
        m = model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
        inputs = [model.action_encoder(torch.cat((pre,actions[:,j:j+1]),1)) for j in range(actions.shape[1])]
    same,cross,actual = [],[],[]
    for j,a in enumerate(inputs):
        actual.append(credit(model,h[:,:2],a,m,y[:,j],0,False)[0])
        pairs = [credit(model,h[:,:2],a,m,y[:,j],3181+i*79)[:2] for i in range(12)]
        s,c = (torch.stack(col) for col in zip(*pairs))
        same.append(s)
        cross.append(c)
    reference = torch.stack(actual,1)
    same,cross = (torch.stack(values,2) for values in (same,cross))
    reference -= reference.mean(1,keepdim=True)
    same -= same.mean(2,keepdim=True)
    cross -= cross.mean(2,keepdim=True)
    per = lambda x:x.sum(-1).mean(-1).numpy()
    norm = per(reference.square())
    def energy(v):
        return per(v[:6].mean(0)*v[6:].mean(0))
    s,c = same-reference,cross-reference
    out = {'ids':ids,'actions':len(inputs),'n_pairs':12,
        'bias_energy_pct':ratios(100*energy(same-cross),norm),
        'systematic_error_saved_pct':ratios(100*(energy(s)-energy(c)),norm),
        'two_draw_error_saved_pct':ratios(100*per((s.square()-c.square()).mean(0)),norm)}
    (HERE/f'dropout-credit-actions-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['bias_energy_pct'],out['systematic_error_saved_pct'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
