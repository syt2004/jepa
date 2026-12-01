"""Cold-start 25-step goal reaching. Each query's recorded actions exactly produce its goal."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from data import read,HERE,ROOT
sys.path.insert(0,str(ROOT/'le-wm'))
from local_cpu import load_model,DATA
from module import Embedder

@torch.inference_mode()
def run(task):
    torch.set_num_threads(3)
    imgs,actions,mean,sd,eps,idx,states=read(task)
    scale=HERE/task/'scale.json'
    if scale.exists():
        stat=json.loads(scale.read_text());mean=np.array(stat['mean']);sd=np.array(stat['sd'])
    zscores=(actions-mean)/sd
    m=load_model(DATA/'weights.pt')
    paths={'pusht':DATA/'weights.pt','reacher':ROOT/'variance-study/reacher/weights.pt'}
    cache=Path('C:/Users/yangliuxiang/.codex/visualizations/2026/11/21/01a1fd49-a647-7491-b5f6-3962112723df/lewm-study-cache')
    m.action_encoder=Embedder(input_dim=5*actions.shape[-1],emb_dim=192)
    m.load_state_dict(torch.load(paths.get(task,cache/task/'weights.pt'),weights_only=True,map_location='cpu'),strict=True)
    m.eval()
    px=torch.from_numpy(imgs).permute(0,1,4,2,3).float()/255
    px=(px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
    z=torch.cat([m.encode({'pixels':part})['emb'] for part in px.split(4)])
    endpoints=[];raw=[];rows=[]
    for q in range(len(z)):
        ids=np.random.default_rng(751+q).choice(np.delete(np.arange(len(z)),q),31,replace=False)
        # Convex mixtures of complete recorded control sequences. No extrapolation.
        pools=[zscores[q:q+1]]+[zscores[q]+alpha*(zscores[ids]-zscores[q]) for alpha in [.02,.25]]
        offers=np.concatenate(pools)
        act=torch.tensor(offers.reshape(1,len(offers),5,-1),dtype=torch.float32)
        hist=px[q,0][None,None,None].expand(1,len(offers),1,-1,-1,-1)
        p=m.rollout({'pixels':hist},act)['predicted_emb'][0,:,-1].double().numpy()
        g=z[q,1].double().numpy();r=p[0]-g
        shift=p[32:]-p[0]
        cost=((p[32:]-g)**2).sum(1);base=r@r
        j=int(cost.argmin());gain=(base-cost[j])/max(base,1e-10)
        # Complete exact cost difference = linear residual term + positive movement term.
        np.testing.assert_allclose(cost-base,2*shift@r+(shift**2).sum(1),atol=1e-8)
        # How much of the actual held-out error aligns with action response? Same 31D random null.
        dirs=p[1:32]-p[0];u,s,v=np.linalg.svd(dirs,full_matrices=False)
        basis=v[:8]
        frac=((basis@r)**2).sum()/max(base,1e-10)
        rows.append(dict(episode=int(eps[q]),index=int(idx[q]),base=float(base),best=float(cost[j]),gain=float(gain),rank=int(1+(cost<base-1e-7).sum()),candidate=j,energy=float(frac),random_gain=float(1-cost.mean()/max(base,1e-10))))
        raw.append((offers[32+j]*sd+mean));endpoints.append(p)
    path=HERE/task;path.mkdir(exist_ok=True)
    np.savez_compressed(path/'observations.npz',pred=endpoints,goal=z[:,1].numpy(),start=z[:,0].numpy(),actions=actions,candidate=raw,mean=mean,sd=sd,eps=eps,idx=idx,**states)
    (path/'queries.json').write_text(json.dumps(rows))
    print(task,'n',len(rows),'median predicted gain',np.median([r['gain'] for r in rows]),'strict',sum(r['gain']>1e-5 for r in rows),'null',np.mean([r['random_gain'] for r in rows]),flush=True)

if __name__=='__main__':run(sys.argv[1])
