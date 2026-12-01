"""Change only position IDs for the deployed LeWM reader, holding states and actions fixed."""
import json
import sys
import numpy as np
import torch
from episodic_displacement import hidden
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    sets=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([p[i] for p in sets]) for i in (0,1))
    ids=np.concatenate([p[2] for p in sets])
    model=model_for(task,u.shape[-1]//5).eval()
    act=model.action_encoder(u)
    layer=model.pred_proj.net[-1]
    ks,ys=[],[]
    for t in range(4):
        h=hidden(model,z[:,t:t+2],act[:,t:t+2])[:,-1]
        ks.append(h)
        ys.append(z[:,t+2]-layer(h))
    features,ytrain=torch.stack(ks,1).double(),torch.stack(ys,1).double()
    stem='aligned-natural' if task=='reacher' else 'choice-branches'
    with np.load(HERE/f'{stem}-{task}.npz') as f:
        pre,prefix,options,goals=[torch.tensor(f[k]) for k in ('pre','prefix','branches','end')]
        test=f['ids'].tolist()
        dist=f['dist']
    assert set(test).isdisjoint(ids)
    n,k,d=goals.shape
    ca=torch.cat((prefix.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
    ac=model.action_encoder(ca)
    writer=hidden(model,pre[:,:2],model.action_encoder(prefix))[:,-1]
    table=model.predictor.pos_embedding
    original=table.clone()
    out=dict(train=ids.tolist(),test=test,seeds={})
    for seed in SEEDS:
        perm=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed+497))
        tr,cal=perm[:80],perm[80:]
        X,Y=features[tr].flatten(0,1),ytrain[tr].flatten(0,1)
        xm,ym=X.mean(0),Y.mean(0)
        X,Y=X-xm,Y-ym
        gram=X@X.T
        best=float('inf')
        for ridge in (.003,.03,.3):
            # Matches the primal trace/feature-width convention of the compact fit.
            W=X.T@torch.linalg.solve(gram+torch.eye(len(X),dtype=X.dtype)*ridge*gram.trace()/X.shape[1],Y)
            bias=ym-xm@W
            for scale in (0.,.25,.5,1.):
                error=float(((features[cal]@W+bias)*scale-ytrain[cal]).square().mean())
                if error<best:
                    best=error
                    upd=(scale*W.float(),scale*bias.float())
        W,b=upd
        p=layer(writer)
        results={}
        for tag,pos in {'01':(0,1),'12':(1,2),'02':(0,2),'012':(0,1,2),'201':(2,0,1),'021':(0,2,1)}.items():
            table[:,:len(pos)].copy_(original[:,list(pos)])
            r={}
            for mode,wr,rd in [('native',False,False),('writer',True,False),('reader',False,True),('shared',True,True)]:
                middle=p+float(wr)*(writer@W+b)
                h=torch.cat((pre[:,:2],middle[:,None]),1)[:,-len(pos):].repeat_interleave(k,0)
                ids_ac=ac[:,-len(pos):]
                key=torch.cat([hidden(model,v,a)[:,-1] for v,a in zip(h.split(64),ids_ac.split(64))])
                pred=(layer(key)+float(rd)*(key@W+b)).reshape_as(goals)
                c=(pred.double()[:,:,None]-goals.double()[:,None]).square().mean(-1)
                r[mode]=pair_metrics(c.numpy(),dist)
            results[tag]=r
            table.copy_(original)
        out['seeds'][str(seed)]=results
    (HERE/f'shared-state-native-slot-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
