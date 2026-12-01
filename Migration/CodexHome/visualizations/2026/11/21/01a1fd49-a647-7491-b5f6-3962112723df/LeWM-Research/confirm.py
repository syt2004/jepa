"""Locked evaluation on disjoint archived start/goal pairs."""
import csv
import sys
import numpy as np
import torch
from storage import HERE,CACHE
from learn import PlanFeatures,recover,select,load_bank
from probe import checkpoint
from planning import rollout
from span import axes,scores

@torch.inference_mode()
def run(task):
    torch.set_num_threads(3)
    m,dim=checkpoint(task)
    net=PlanFeatures(5*dim).eval()
    net.load_state_dict(torch.load(HERE/task/'features.pt',weights_only=True))
    scalar=PlanFeatures(5*dim).eval()
    scalar.load_state_dict(torch.load(HERE/task/'scalar.pt',weights_only=True))
    torch.manual_seed(1729)
    untrained=PlanFeatures(5*dim).eval()
    raw=np.load(HERE/task/'confirm.npz')
    assert not set(raw['indices'][:,0]) & set(np.load(HERE/task/'pairs.npz')['indices'][:,0])
    px=torch.from_numpy(raw['pixels']).permute(0,1,4,2,3).float()/255
    px=(px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
    pairs=torch.cat([m.encode({'pixels':v})['emb'] for v in px.split(4)])
    train=[]
    for q in range(8):
        _,_,zz,_=load_bank(CACHE/task/'banks'/f'{q:02d}-00.npz')
        train.append((zz-zz.mean(0)).double().numpy())
    global_basis=axes(np.concatenate(train))[:,:16]
    rows=[]
    for q,(h,g) in enumerate(pairs):
        mean=torch.zeros(5,dim);sd=torch.ones_like(mean)
        rng=torch.Generator().manual_seed(77111+q)
        for s in range(30 if q<4 else 1):
            a=torch.randn(300,5,dim,generator=rng)*sd+mean
            a[0]=mean
            z=rollout(m,h,a)
            c=(z-g).square().sum(-1)
            elite=c.topk(30,largest=False).indices
            opts={'learned':select(net,a,h,z[:64],g),
                  'untrained':select(untrained,a,h,z[:64],g),
                  'random160':torch.arange(64,160),
                  'scalar':64+recover(scalar(a,h-g),c[:64,None]).flatten().topk(96,largest=False).indices}
            pilot=z[1:100].double().numpy()
            base=pilot.mean(0)
            local=axes(pilot-base)[:,:16]
            query=z[100:].double().numpy()
            local_energy=scores(query,g.numpy(),base,local,None)[0]
            global_energy=scores(query,g.numpy(),base,global_basis,None)[0]
            for name,others in opts.items():
                ids=torch.cat([torch.arange(64),others])
                top=ids[c[ids].topk(30,largest=False).indices]
                loss=(c[top].mean()-c[elite].mean())/(c.max()-c.min()).clamp_min(1e-8)
                rows.append(dict(query=q,round=s+1,method=name,recall=torch.isin(elite,ids).float().mean().item(),loss=loss.item(),local_energy=local_energy,global_energy=global_energy))
            mean,sd=a[elite].mean(0),a[elite].std(0)
        print(task,q,flush=True)
    with (HERE/task/'confirm.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':run(sys.argv[1])
