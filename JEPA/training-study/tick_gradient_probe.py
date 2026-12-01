"""One factual gradient per subspace; compare transferable improvement at matched input change."""
import json
import numpy as np
import torch
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from tick_null_train import rollout
from trace_offset import test_sets
from witness_switch import pair_metrics
from action_plane_summary import summarize


def run(task):
    parts=[panel(task,ROOT/f/task/'observations.npz') for f in ('prospective','timing','replication')]
    ids=np.concatenate([p[2] for p in parts])
    x,u=[torch.cat([p[j] for p in parts]).unfold(1,length,1).transpose(2,3).flatten(0,1)
         for j,length in ((0,4),(1,3))]
    dim=u.shape[-1]//5
    model=model_for(task,dim).eval().requires_grad_(False)
    w=model.action_encoder.patch_embed.weight.squeeze(-1).double()
    mean=torch.eye(dim,dtype=w.dtype).repeat(1,5)/5**.5
    complement=torch.linalg.svd(mean,full_matrices=True).Vh[dim:].T
    w0=w@complement
    ordered=complement@torch.linalg.eigh(w0.T@w0).eigenvectors
    half=ordered.shape[1]//2
    ac=model.action_encoder(u)
    tests={}
    for name,(eid,h,pre,opts,y,d) in test_sets(task,set(ids)).items():
        n,k=y.shape[:2]
        a=torch.cat((pre.repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1)
        tests[name]=(h.repeat_interleave(k,0),a,y.double(),d,model.action_encoder(a))
        assert set(ids).isdisjoint(eid)
    out={'train':ids.tolist(),'rank':int(torch.linalg.matrix_rank(w)),'modes':half,'seeds':{}}
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(ids),generator=rng)
        fit=(3*perm[:80,None]+torch.arange(3)).flatten()
        cal=(3*perm[80:,None]+torch.arange(3)).flatten()
        random=complement@torch.linalg.qr(torch.randn(complement.shape[1],half,generator=rng,dtype=torch.double)).Q
        row={}
        for mode,basis in [('weak',ordered[:,:half]),('strong',ordered[:,-half:]),('random',random)]:
            raw=u.double()@basis
            gram=raw[fit].flatten(0,1).T@raw[fit].flatten(0,1)/(len(fit)*3)
            val,vec=torch.linalg.eigh(gram)
            basis=(basis@(vec*torch.rsqrt(val+.001*val.mean().clamp_min(1e-14)))@vec.T).float()
            coordinates=u@basis
            delta=torch.zeros(half,ac.shape[-1],requires_grad=True)
            def risk(ix,update):
                mid,q=rollout(model,x[ix,:2],ac[ix]+coordinates[ix]@update)
                return (mid-x[ix,2]).square().mean()+(q-x[ix,3]).square().mean()
            grad,=torch.autograd.grad(risk(fit,delta),delta)
            with torch.no_grad():
                action_rms=(ac[fit]-ac[fit].mean((0,1),keepdim=True)).square().mean().sqrt()
                actual=(coordinates[fit]@grad).square().mean().sqrt().clamp_min(1e-14)
                direction=-grad*(.1*action_rms/actual)
                risks={alpha:float(risk(cal,alpha*direction)) for alpha in (0.,.0625,.25,1.,4.)}
                best=min(risks,key=risks.get)
                row[mode]={'scale':best,'risk':risks,'panels':{}}
                for name,(h,a,y,d,codes) in tests.items():
                    change=(a@basis)@direction
                    scores={}
                    for key,coef in [('native',0.),('common_step',.25),('calibrated',best)]:
                        _,q=rollout(model,h[:,:2],codes+coef*change)
                        c=(q.double().reshape_as(y)[:,:,None]-y[:,None]).square().mean(-1).numpy()
                        scores[key]=pair_metrics(c,d)
                    row[mode]['panels'][name]=scores
        out['seeds'][str(seed)]=row
    out['summary']={}
    for name in tests:
        out['summary'][name]={}
        for setting in ('calibrated','common_step'):
            rep={m:[out['seeds'][str(s)][m]['panels'][name][setting] for s in SEEDS] for m in ('weak','strong','random')}
            rep['native']=[out['seeds'][str(s)]['weak']['panels'][name]['native'] for s in SEEDS]
            out['summary'][name][setting]={'vs_native':summarize(rep,'native'),'vs_random':summarize(rep,'random')['weak']}
    (HERE/f'tick-gradient-probe-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['summary']['natural']['calibrated']['vs_random'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in ('reacher','pusht','cube','tworooms'):
        run(task)
