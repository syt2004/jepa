"""Run independent 30-round CEM searches. Time after the shared two-image encoding."""
import csv
import sys
import time
import numpy as np
import torch
from learn import PlanFeatures,select,PILOTS,load_bank
from probe import checkpoint
from storage import HERE,CACHE


def rollout(m,h,actions):
    z=h.expand(len(actions),1,-1)
    e=m.action_encoder(actions)
    for s in range(actions.size(1)):
        znew=m.predict(z[:,-3:],e[:,max(0,s-2):s+1])[:,-1:]
        z=torch.cat([z,znew],1)
    return z[:,-1]


@torch.inference_mode()
def execute(m,net,dim,q,h,g,mode):
    rng=torch.Generator().manual_seed(9811+q)
    mean=torch.zeros(5,dim);sd=torch.ones_like(mean)
    tm=time.perf_counter()
    for s in range(30):
        # Use common random numbers even when the controls have diverged.
        a=torch.randn((300,5,dim),generator=rng)*sd+mean
        a[0]=mean
        if mode=='learned':
            pilot=rollout(m,h,a[:PILOTS])
            others=select(net,a,h,pilot,g)
            chosen=torch.cat([a[:PILOTS],a[others]],0)
            out=torch.cat([pilot,rollout(m,h,a[others])])
        else:
            chosen=a[:160] if mode=='equal_budget' else a
            out=rollout(m,h,chosen)
        costs=(out-g).square().sum(-1)
        elite=chosen[costs.topk(30,largest=False).indices]
        mean,sd=elite.mean(0),elite.std(0)
    seconds=time.perf_counter()-tm
    endpoint=rollout(m,h,mean[None])[0]
    return seconds,float((endpoint-g).square().sum()),mean.numpy()

def main(task):
    torch.set_num_threads(4)
    model,dim=checkpoint(task)
    net=PlanFeatures(dim*5).eval()
    net.load_state_dict(torch.load(HERE/task/'features.pt',weights_only=True))
    rows=[]
    for q in range(8,12):
        path=CACHE/task/'banks'/f'{q:02d}-00.npz'
        actions,h,z,g=load_bank(path)
        with torch.inference_mode():
            check=rollout(model,h,actions[:16])
            torch.testing.assert_close(check,z[:16],atol=.0002,rtol=.0002)
        initial=(z-g).square().sum(-1)
        spread=float(initial.max()-initial.min())
        outputs={}
        for mode in np.random.default_rng(992+q).permutation(['full','learned','equal_budget']):
            sec,cost,act=execute(model,net,dim,q,h,g,mode)
            rows.append(dict(query=q,method=mode,seconds=sec,terminal_cost=cost,initial_range=spread))
            outputs[mode]=act
            print(task,q,mode,round(sec,3),round(cost,3),flush=True)
        np.savez(HERE/task/f'final-actions-{q}.npz',**outputs)
        with (HERE/task/'planning.csv').open('w',newline='') as file:
            w=csv.DictWriter(file,fieldnames=rows[0]); w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main(sys.argv[1])
