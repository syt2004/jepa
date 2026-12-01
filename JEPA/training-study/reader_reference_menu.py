"""Do action preferences change if only independent background clips set the reader's BN moments?"""
import json
import itertools
import numpy as np
import torch

from method_pilot import HERE
from temporal_batch_probe import collect
from trace_offset import test_sets
from witness_switch import pair_metrics


def comparisons(cost,dist):
    k=cost.shape[1]
    ix=np.array([(i,j,g,h) for i,j in itertools.combinations(range(k),2)
                 for g,h in itertools.combinations([p for p in range(k) if p not in (i,j)],2)])
    i,j,g,h=ix.T
    def diffs(c):
        return np.stack((c[:,j,g]-c[:,i,g],c[:,j,h]-c[:,i,h]),-1)
    physical=diffs(dist)
    keep=(physical.prod(-1)<0)&(np.abs(physical).min(-1)>.01)
    raw=diffs(cost)[keep]
    return np.sign(raw).flatten(),np.sign(raw[:,0]-raw[:,1])


@torch.no_grad()
def run(task):
    m,cls,a,ids=collect(task)
    lin,bn,act,head=m.pred_proj.net
    hist=m.projector(cls[:,:3].reshape(-1,cls.shape[-1])).reshape(len(cls),3,-1)
    bank=lin(m.predictor(hist,a[:,:3])).double()
    sums,squares=bank.sum(1),bank.square().sum(1)
    ids=set((ids//101 if task=='pusht' else ids).tolist())
    out={}
    for tag,(held,h,prev,opts,y,dist) in test_sets(task,set()).items():
        keep=~np.isin(held,list(ids))
        if not keep.any():
            continue
        h,prev,opts,y,dist=h[keep],prev[keep],opts[keep],y[keep],dist[keep]
        n,k=y.shape[:2]
        mid=m.predict(h[:,:2],m.action_encoder(prev))[:,-1]
        state=torch.cat((h[:,:2],mid[:,None]),1).repeat_interleave(k,0)
        cmds=torch.cat((prev.repeat_interleave(k,0),opts.reshape(n*k,1,-1)),1)
        action=m.action_encoder(cmds)
        v=torch.cat([lin(m.predictor(state[ix],action[ix])[:,-1]) for ix in torch.arange(n*k).split(48)])
        orig=head(act(bn(v))).reshape_as(y)
        def cost(pred):
            return (pred[:,:,None].double()-y[:,None].double()).square().mean(3).numpy()
        base=pair_metrics(cost(orig),dist)
        total=sum(base['trials'])
        out[tag]=dict(starts=int(keep.sum()),eligible=total,base=100*sum(base['correct'])/total,batch={})
        for bs in (8,128):
            rng=torch.Generator().manual_seed(2241)
            signs={key:[] for key in ('full','shift','contrast')}
            points=[]
            hits=[]
            for _ in range(32):
                idx=torch.randint(len(bank),(bs,),generator=rng)
                mu=sums[idx].sum(0)/(bs*3)
                var=squares[idx].sum(0)/(bs*3)-mu.square()
                q=head(act((v-mu.float())*torch.rsqrt(var.float()+bn.eps)*bn.weight+bn.bias)).reshape_as(y)
                delta=q-orig
                shift=delta.mean(1,keepdim=True)
                for key,est in (('full',q),('shift',orig+shift),('contrast',q-shift)):
                    c=cost(est)
                    signs[key].append(comparisons(c,dist))
                    if key=='full':
                        hits.append(100*sum(pair_metrics(c,dist)['correct'])/total)
                points.append(q)
            rate={}
            for key,probes in signs.items():
                rate[key]=[]
                for arr in zip(*probes):
                    s=np.stack(arr)
                    # Exact probability of unequal decisions between two distinct reference draws.
                    same=sum((s==v0).sum(0)*((s==v0).sum(0)-1) for v0 in (-1,0,1))
                    rate[key].append(100*float((1-same/(len(s)*(len(s)-1))).mean()))
            avg=100*sum(pair_metrics(cost(torch.stack(points).mean(0)),dist)['correct'])/total
            out[tag]['batch'][str(bs)]=dict(disagreement=rate,mean_correct=np.mean(hits),
                                           average_prediction=avg,sd_correct=np.std(hits,ddof=1))
    (HERE/f'reader-reference-menu-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['natural']['batch']['128']['disagreement'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in ('cube','reacher','pusht','tworooms'):
        run(name)
