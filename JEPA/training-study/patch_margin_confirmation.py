"""Independent action menu. Test the supervision itself before attributing failure to optimization."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, model_for
from patch_origin_choices import Retile, VIEWS
from patch_margin_training import rollout
from image_slice_evidence import triples, evaluate
from target_bisector import cost
from action_plane_summary import summarize
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        ids, frames, a, raw, phys = (f[k] for k in ('ids','goal','pre','u','physical'))
        frames = np.concatenate((f['h'], frames), axis=1)
    with np.load(HERE/f'patch-margin-logs-{task}.npz') as f:
        assert not set(ids) & set(f['ids'])
    with np.load(HERE/f'patch-origin-emb-{task}.npz') as f:
        assert not set(ids) & set(f['ids'])
    m = model_for(task, raw.shape[-1]//5).requires_grad_(False).eval()
    tile = Retile(m)
    flat = frames.reshape(-1,*frames.shape[2:])
    panels = {}
    for view in ('native','x7'):
        enc = torch.cat([tile.encode(flat[t:t+12], *VIEWS[view]) for t in range(0,len(flat),12)])
        enc = enc.reshape(len(frames),frames.shape[1],-1)
        y = enc[:,2:].double().numpy()
        p = rollout(m,enc[:,:2],torch.from_numpy(a),torch.from_numpy(raw)[None].expand(len(frames),-1,-1))
        panels[view] = (cost(p.double().numpy(),y),cost(y,y))
    dual={}
    for role,j in [('predicted',0),('observed',1)]:
        dual[role] = summarize({k:[pair_metrics(v[j],phys)] for k,v in panels.items()},'native')
    # An oracle for this experiment can read factual endpoints after execution. It
    # corrects ranking margins directly, without a training proxy or a learned head.
    i,j,g = triples(phys.shape[-1])
    def gap(c):
        return c[:,j,g]-c[:,i,g]
    native,shifted=(gap(panels[v][0]) for v in ('native','x7'))
    e0=native-gap(panels['native'][1])
    e7=shifted-gap(panels['x7'][1])
    truth=gap(phys)
    valid=np.abs(truth)>.01
    scores={}
    for key, direction in {'own':e0,'common':(e0+e7)/2,'shuffled':(e0+np.roll(e7,1,axis=0))/2}.items():
        # Same total adjustment per starting pose. No physical labels set its strength.
        adj=direction*np.linalg.norm(e0,axis=1,keepdims=True)/np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
        scores[key]=native-adj
    paired={ref:evaluate(np.sign(scores[ref]),np.sign(truth),np.sign(scores['common']),valid,np.ones_like(valid))
            for ref in ('own','shuffled')}
    out={'ids':ids.tolist(),'dual':dual,'oracle':paired,'valid':int(valid.sum())}
    (HERE/f'patch-margin-confirmation-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,dual,paired['own']['net_pp'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
