"""Check linear reconstruction of the unread coordinate on actual within-start action differences."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from method_pilot import HERE,SEEDS
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from state_mean_readout import select
from trace_offset import test_sets


def run(task):
    ids,z,_ = training_data(task,set())
    panels = test_sets(task,set())
    panels['twelve'] = native_bank(task)
    z = z.double()
    axis = torch.ones(z.shape[-1],dtype=z.dtype)/z.shape[-1]**.5
    def split(x):
        s = x@axis
        return x-s[...,None]*axis,s[...,None]
    records = {tag:[] for tag in panels}
    for seed in SEEDS:
        order = torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
        xf,yf = split(z[order[:80]].flatten(0,1))
        xv,yv = split(z[order[80:]].flatten(0,1))
        w,b = select(xf,yf,xv,yv)
        for tag,(held,_,_,_,y,_) in panels.items():
            assert set(held).isdisjoint(ids)
            vis,scalar = split(y.double())
            residual = scalar-vis@w-b
            around = lambda v:(v-v.mean(1,keepdim=True)).square().mean((1,2)).numpy()
            records[tag].append((around(residual),around(scalar)))
    out = {}
    for tag,rows in records.items():
        err,den = [np.mean(v,0) for v in zip(*rows)]
        out[tag] = {'ids':panels[tag][0],'within_start_recovered_pct':ratios(100*(den-err),den)}
    (HERE/f'state-mean-actions-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['twelve']['within_start_recovered_pct'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
