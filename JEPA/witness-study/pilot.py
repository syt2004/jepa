"""Cross-fitted last-layer probe, same capacity, updates, initialisation and data for all losses."""
from pathlib import Path
import json,sys
import torch
import numpy as np

ROOT=Path(__file__).resolve().parent
def test(task):
    torch.set_num_threads(2)
    data=np.load(ROOT/task/'observations.npz')
    pred=torch.tensor(data['pred'],dtype=torch.float32)
    g=torch.tensor(data['goal']).float()
    h=torch.tensor(data['start']).float().unsqueeze(1).expand_as(pred)
    feat=torch.cat((h,pred),-1)
    results=[]
    folds=np.array_split(np.random.default_rng(912).permutation(len(g)),4)
    for fold,held in enumerate(folds):
        train=np.setdiff1d(np.arange(len(g)),held)
        mean=feat[train,0].mean(0)
        features=(feat-mean)/feat[train,0].std(0).clamp_min(.1)
        features=torch.cat((features,torch.ones_like(features[:,:,:1])),dim=-1)
        features[:,:,:-1]/=np.sqrt(384.)
        for mode in ['baseline','mse','tangent','swapped']:
            W=torch.zeros(features.shape[-1],192,requires_grad=True)
            opt=torch.optim.AdamW([W],lr=.02)
            if mode!='baseline':
                for step in range(100):
                    r=pred[train,0]+features[train,0]@W-g[train]
                    loss=r.square().mean()
                    # Use four source directions; score disjoint test episodes.
                    ids=(np.arange(4)+4*step)%31+1
                    x=pred[train][:,ids]-pred[train,:1]
                    u,s,_=torch.linalg.svd(x.transpose(1,2),full_matrices=False)
                    if mode=='swapped':u=u.roll(1,0)
                    if mode in ['swapped','tangent']:
                        loss=loss+((u.transpose(1,2)@r[:,:,None]).square().sum(1)).mean()/192.
                    opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                z=pred[held]+features[held]@W;cost=(z-g[held,None]).square().sum(-1)
                best=cost[:,32:].min(1).values
                for i,q in enumerate(held):
                    results.append(dict(query=int(q),mode=mode,fold=fold,wrong=bool(best[i]<cost[i,0]-1e-7),base=float(cost[i,0]),gap=float((cost[i,0]-best[i]).clamp_min(0))))
    (ROOT/task/'pilot.json').write_text(json.dumps(results))
    print(task,[(m,sum(r['wrong'] for r in results if r['mode']==m)) for m in ['baseline','mse','tangent','swapped']])
if __name__=='__main__':test(sys.argv[1])
