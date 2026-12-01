"""Learn within-population coordinates; use only pilot endpoints at inference."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from storage import CACHE,HERE

PILOTS,SHORT,WIDTH=64,96,32

class PlanFeatures(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.context=nn.Linear(192,64)
        self.plan=nn.Linear(2*width,128)
        self.mod=nn.Linear(64,256)
        self.out=nn.Sequential(nn.SiLU(),nn.Linear(128,WIDTH))

    def forward(self,a,h):
        a=a.flatten(1)
        relative=(a-a.mean(0))/a.std(0).clamp_min(.02)
        hidden=self.plan(torch.cat([a,relative],1))
        scale,shift=self.mod(torch.tanh(self.context(h))).chunk(2,-1)
        return self.out(hidden*(1+scale)+shift)


def recover(feature,observed,return_all=False):
    k=len(observed)
    x=feature-feature[:k].mean(0)
    x=x/x[:k].std(0).clamp_min(.001)
    cov=x[:k].T@x[:k]
    mean=observed.mean(0)
    b=torch.linalg.solve(cov+.15*k*torch.eye(x.size(-1),device=x.device),
                         x[:k].T@(observed-mean))
    return (x if return_all else x[k:])@b+mean

def load_bank(file):
    with np.load(file) as f:
        return tuple(torch.from_numpy(f[k]) for k in ['acts','start','pred','goal'])

def fit(task,scalar=False):
    banks=CACHE/task/'banks'
    train=[load_bank(banks/f'{q:02d}-{s:02d}.npz') for q in range(8) for s in range(8)]
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    net=PlanFeatures(train[0][0][0].numel())
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for it in range(650):
        a,h,z,g=train[int(torch.randint(len(train),(1,)))]
        if scalar:
            h=h-g
            z=(z-g).square().sum(-1,keepdim=True)
        perm=torch.randperm(len(a))
        feat=net(a,h)[perm]
        ref=z[perm]
        pred=recover(feat,ref[:PILOTS])
        loss=(pred-ref[PILOTS:]).square().mean()/ref.var(0).mean().clamp_min(1e-8)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step()
    torch.save(net.state_dict(),HERE/task/('scalar.pt' if scalar else 'features.pt'))

def select(net,a,h,z_pilot,goal):
    pred=recover(net(a,h),z_pilot)
    return PILOTS+(pred-goal).square().sum(-1).topk(SHORT,largest=False).indices

def quadratic_cost(feature,z_pilot,goal):
    k=len(z_pilot)
    zhat=recover(feature,z_pilot,return_all=True)
    quadratic=(zhat-zhat[:k].mean(0)).square().sum(-1)
    target=(z_pilot-goal).square().sum(-1)
    affine=recover(feature,(target-quadratic[:k])[:,None]).flatten()
    return quadratic[k:]+affine

@torch.no_grad()
def audit(task):
    torch.set_num_threads(2)
    banks=CACHE/task/'banks'
    a,_,_,_=load_bank(banks/'00-00.npz')
    torch.manual_seed(1729)
    untrained=PlanFeatures(a[0].numel()).eval()
    net=PlanFeatures(a[0].numel()).eval()
    net.load_state_dict(torch.load(HERE/task/'features.pt',weights_only=True))
    proj=torch.linalg.qr(torch.randn(192,WIDTH,generator=torch.Generator().manual_seed(9391)))[0]
    rows=[]
    for file in sorted(banks.glob('*.npz')):
        q,s=map(int,file.stem.split('-'))
        if q<8:continue
        a,h,z,g=load_bank(file)
        full=(z-g).square().sum(-1)
        truth=full.topk(30,largest=False).indices
        pilots=torch.arange(PILOTS)
        scalar=recover(net(a,h),full[:PILOTS,None]).flatten()
        oracle=recover(z@proj,z[:PILOTS])
        choices={'learned': select(net,a,h,z[:PILOTS],g),
                 'calibrated':PILOTS+quadratic_cost(net(a,h),z[:PILOTS],g).topk(SHORT,largest=False).indices,
                 'direct_cost':PILOTS+scalar.topk(SHORT,largest=False).indices,
                 'untrained':select(untrained,a,h,z[:PILOTS],g),
                 'equal_budget':torch.arange(PILOTS,PILOTS+SHORT),
                 'sketch_oracle':PILOTS+(oracle-g).square().sum(-1).topk(SHORT,largest=False).indices}
        for method,ids in choices.items():
            pool=torch.cat([pilots,ids]); selected=pool[full[pool].topk(30,largest=False).indices]
            regret=(full[selected].mean()-full[truth].mean())/(full.max()-full.min()).clamp_min(1e-8)
            rows.append(dict(query=q,round=s+1,method=method,recall=torch.isin(truth,selected).float().mean().item(),regret=regret.item(),best=int(torch.isin(full.argmin(),pool))))
    with (HERE/task/'learned.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for method in choices:
        v=[r['recall'] for r in rows if r['method']==method]
        print(task,method,len(v),np.mean(v))

if __name__=='__main__':
    if sys.argv[2]=='scalar': fit(sys.argv[1],True)
    else: {'fit':fit,'audit':audit}[sys.argv[2]](sys.argv[1])
