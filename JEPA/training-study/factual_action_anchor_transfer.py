"""Is the factual outcome informative beyond an oracle-tuned constant anchor?"""
import argparse
import json

import numpy as np
import torch

from forecast_rotation import branch
from action_frame_coordinates import run as replay
from method_pilot import HERE, model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from trace_offset import test_sets


def with_middle(task, bank):
    def first_option(base, info, model):
        first = base[:1]
        return ((first+first[:,::-1])/2-(first-first[:,::-1])/2).astype(base.dtype)
    ids,_,ctx,pre,acts,end,_,_ = replay(task,repeat=True,plane_experiment=True,order_experiment=True,
                                        donor_offset=12,action_transform=first_option,return_order_middle=True)
    assert ids == bank[0]
    torch.testing.assert_close(ctx[:,:2],bank[1],atol=4e-5,rtol=4e-5)
    torch.testing.assert_close(end[:,0],bank[4][:,0],atol=4e-5,rtol=4e-5)
    torch.testing.assert_close(pre,bank[2])
    torch.testing.assert_close(acts[0],bank[3][0,0])
    return ids,ctx,*bank[2:]


@torch.no_grad()
def measure(model,bank):
    ids,h,pre,acts,y,_ = bank
    n,k = acts.shape[:2]
    mid = model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
    real = h[:,2]
    pred = lambda state:branch(model,h,pre,acts,state).double()
    p,z = pred(mid),pred(real)
    gap,err = p-z,p-y
    w = ((err*gap).sum(-1)/gap.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
    diff = y[:,:,None]-y[:,None]
    def risk(v):
        return ((v[:,:,None]-v[:,None]-diff).square().mean(-1).sum(-1)/(k-1)).numpy()
    grid = np.linspace(0,1,21)
    losses = np.stack([risk(pred(mid+float(s)*(real-mid))) for s in grid])
    def factual_risk(w):
        errors = []
        for a in range(k):
            v = pred(mid+w[:,a,None].to(mid)*(real-mid))
            errors.append(((v-v[:,a:a+1])-(y-y[:,a:a+1])).square().mean(-1).sum(-1)/(k-1))
        return torch.stack(errors,1).numpy()
    factual = factual_risk(w)
    wrong_history = factual_risk(w.roll(1,0))
    wrong_action = factual_risk(w.roll(1,1))
    # Evaluate each start at the best constant from every OTHER start.
    by_start = losses.mean(2)
    cross = (by_start.sum(1,keepdims=True)-by_start).argmin(0)
    references = {'predicted':by_start[0], 'observed':by_start[-1],
                  'global':by_start[cross,np.arange(n)],'foreign_history':wrong_history.mean(1),
                  'foreign_action':wrong_action.mean(1)}
    # The common displacement explanation predicts a factual projection calibrated to
    # the response difference of the alternative action, independently of the native offset.
    lo = p[:,:,None]-p[:,None]
    change = z[:,:,None]-z[:,None]-lo
    energy = change.square().sum((2,3))
    opt = (((diff-lo)*change).sum((2,3))/energy.clamp_min(1e-20)).clamp(0,1)
    distance = energy*(w-opt).square()
    shuffled = energy*(w.roll(1,0)-opt).square()
    return dict(ids=ids,actions=k,grid=grid.tolist(),selected=grid[cross].tolist(),
                relative={ref:ratios(100*(loss-factual.mean(1)),loss) for ref,loss in references.items()},
                factual_mean=float(w.mean()),optimal_chord_mean=float(opt.mean()),
                informative_on_linear_chord=ratios(100*(shuffled-distance).mean(1).numpy(),
                                                   shuffled.mean(1).numpy()),
                start_mse=factual.mean(1).tolist())


if __name__=='__main__':
    # Each simulator initializes a task-specific stable_worldmodel package in this process.
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('reacher','pusht','cube','tworooms'))
    task=parser.parse_args().task
    torch.set_num_threads(2)
    extra = native_bank(task)
    tests = test_sets(task,set(extra[0]))
    model = model_for(task,extra[3].shape[-1]//5).eval().requires_grad_(False)
    out = {tag:measure(model,v) for tag,v in {'six':tests['natural'],'eight':tests['shared'],
                                              'twelve':with_middle(task,extra)}.items()}
    (HERE/f'factual-action-anchor-transfer-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,{tag:v['relative']['global'] for tag,v in out.items()},flush=True)
