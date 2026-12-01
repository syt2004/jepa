"""Fit a zero-initialized bypass for controls discarded by the deployed Cube encoder."""
import json
import numpy as np
import torch
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from trace_offset import test_sets
from witness_switch import pair_metrics


def design(model):
    w=model.action_encoder.patch_embed.weight.squeeze(-1).double()
    mean=torch.eye(5,dtype=w.dtype).repeat(1,5)/(5**.5)
    centered=torch.eye(25,dtype=w.dtype)-mean.T@mean
    _,s,v=torch.linalg.svd(w@centered,full_matrices=False)
    row=v[s>1e-10]
    values,vectors=torch.linalg.eigh(centered-row.T@row)
    return row.float(),vectors[:,values>.5].T.float()


def rollout(model,h,ac):
    mid=model.predict(h[:,:2],ac[:,:2])[:,-1:]
    q=model.predict(torch.cat((h[:,:2],mid),1),ac)[:,-1]
    return mid[:,0],q


def run():
    torch.set_num_threads(2)
    m=model_for('cube',5).eval().requires_grad_(False)
    parts=[panel('cube',ROOT/f/'cube/observations.npz') for f in ('prospective','timing','replication')]
    ids=np.concatenate([p[2] for p in parts])
    x,u=[torch.cat([p[j] for p in parts]).unfold(1,length,1).transpose(2,3).flatten(0,1)
         for j,length in ((0,4),(1,3))]
    row,null=design(m)
    assert row.shape==null.shape==(10,25)
    ac=m.action_encoder(u)
    natural=test_sets('cube',set(ids))['natural']
    def bank(panel):
        ids,h,pre,opts,y,dist=panel
        n,k=y.shape[:2]
        if opts.ndim==2:
            opts=opts[None].expand(n,-1,-1)
        raw=torch.cat((pre.repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1)
        return ids,h.repeat_interleave(k,0),raw,y.double(),dist
    natural=bank(natural)
    assert set(ids).isdisjoint(natural[0])
    @torch.no_grad()
    def measure(basis,weight,scale,b,synthetic):
        _,h,raw,y,d=b
        encoded=m.action_encoder(raw)+scale*(raw@basis.T)@weight
        _,p=rollout(m,h,encoded)
        p=p.double().reshape_as(y)
        c=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
        result={'physical':pair_metrics(c,d)}
        if synthetic:
            n=len(p)
            for name,i in [('null',0),('row',2)]:
                dp=p[:,i+1::4]-p[:,i::4]
                dy=y[:,i+1::4]-y[:,i::4]
                ix=np.arange(i,24,4)
                v=torch.tensor(d[:,ix,ix+1]>.01)
                dots=(dp*dy).sum(-1)
                signs=torch.where(dp.abs().amax(-1)>1e-5,dots.sign(),0.)
                result[name]={'correct':(((1+signs)/2)*v).sum(1).tolist(),'trials':v.sum(1).tolist(),
                    'error':(dp-dy).square().sum((1,2)).tolist(),'energy':dy.square().sum((1,2)).tolist(),
                    'output_energy':dp.square().sum((1,2)).tolist()}
        return result
    blank=torch.zeros(10,ac.shape[-1])
    out={'train':ids.tolist(),'natural_ids':list(map(int,natural[0])),
         'native':{'natural':measure(null,blank,0.,natural,False)},'seeds':{}}
    saved={}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=gen)
        tr=(3*order[:80,None]+torch.arange(3)).flatten()
        cal=(3*order[80:,None]+torch.arange(3)).flatten()
        batches=[tr[torch.randperm(len(tr),generator=gen)[:24]] for _ in range(96)]
        runs={}
        for mode in ('null','row','shuffled'):
            basis=row if mode=='row' else null
            phi=u@basis.T
            delta=torch.zeros_like(blank,requires_grad=True)
            opt=torch.optim.AdamW([delta],lr=.003,weight_decay=.001)
            def risk(ix,scale,shuffle=False):
                v=phi[ix].roll(1,0) if shuffle else phi[ix]
                z=x[ix]
                mid,q=rollout(m,z[:,:2],ac[ix]+scale*(v@delta))
                return (mid-z[:,2]).square().mean()+(q-z[:,3]).square().mean()
            for ix in batches:
                loss=risk(ix,1.,mode=='shuffled')
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                candidates=(0.,.125,.25,.5,1.)
                risks=[float(risk(cal,s)) for s in candidates]
                scale=candidates[int(np.argmin(risks))]
                runs[mode]={'scale':scale,'calibration':risks,'natural':measure(basis,delta,scale,natural,False)}
                saved[(seed,mode)]=basis,delta.detach().clone(),scale
        out['seeds'][str(seed)]=runs
        print(seed,'null directions',flush=True)
    with np.load(HERE/'tick-null-cube-bank.npz') as f:
        nullbank=bank((f['ids'],torch.from_numpy(f['h']),torch.from_numpy(f['pre']),torch.from_numpy(f['u']),
                       torch.from_numpy(f['y']).flatten(1,2),f['dist']))
    assert set(ids).isdisjoint(nullbank[0])
    out['synthetic_ids']=list(map(int,nullbank[0]))
    out['native']['synthetic']=measure(null,blank,0.,nullbank,True)
    for (seed,mode),(basis,delta,scale) in saved.items():
        runs=out['seeds'][str(seed)][mode]
        runs['synthetic']=measure(basis,delta,scale,nullbank,True)
        runs['full_step']=measure(basis,delta,1.,nullbank,True)
    (HERE/'tick-null-training.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
