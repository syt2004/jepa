"""A single shared readout-weight step under pooled, chronological, random-group or frozen moments."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from action_gradient_transfer import summarize
from action_plane_summary import summarize as accuracy
from method_pilot import HERE, SEEDS
from temporal_batch_probe import collect
from trace_offset import test_sets
from witness_switch import pair_metrics


def features(head,x,mode,gen):
    b,t,_=x.shape
    lin,bn,nonlinear,_=head.net
    value=lin(x).flatten(0,1)
    if mode=='frozen':
        return nonlinear(bn(value)).reshape(b,t,-1)
    groups=torch.arange(len(value)).reshape(1,-1)
    if mode=='slot':
        groups=groups.reshape(b,t).T
    if mode=='mixed':
        groups=torch.randperm(len(value),generator=gen).reshape(t,b)
    output=torch.empty_like(value)
    for indices in groups:
        output[indices]=F.batch_norm(value[indices],None,None,bn.weight,bn.bias,True,0.,bn.eps)
    return nonlinear(output).reshape(b,t,-1)


@torch.no_grad()
def run(task, references=False):
    m,cls,act,ids=collect(task)
    head=m.pred_proj.net[-1]
    weight=head.weight.clone()
    groups=ids//101 if task=='pusht' else ids
    panels={}
    for tag,(held,h,prev,opts,y,dist) in test_sets(task,set()).items():
        keep=~np.isin(held,groups)
        if not keep.any():
            continue
        panels[tag]=(np.asarray(held)[keep].tolist(),h[keep],prev[keep],opts[keep],y[keep],dist[keep])
    def score():
        rows={}
        for tag,(_,h,prev,opts,y,dist) in panels.items():
            p=m.predict(h[:,:2],m.action_encoder(prev))[:,-1]
            hist=torch.cat((h[:,:2],p[:,None]),1).repeat_interleave(opts.shape[1],0)
            raw=torch.cat((prev.repeat_interleave(opts.shape[1],0),opts.flatten(0,1)[:,None]),1)
            encoded=m.action_encoder(raw)
            q=torch.cat([m.predict(hist[ix],encoded[ix])[:,-1] for ix in torch.arange(len(hist)).split(48)]).reshape_as(y)
            e=(q-y).double().square().mean((1,2))
            cost=(q[:,:,None].double()-y[:,None].double()).square().mean(3)
            rows[tag]=(e,pair_metrics(cost.numpy(),dist))
        return rows
    base=score()
    z=m.projector(cls.flatten(0,1)).reshape_as(cls)
    out={'held':{tag:v[0] for tag,v in panels.items()},'runs':{}}
    raw_scores={}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        # Hold entire reset groups out of calibration, even when the raw logs contain several paths.
        perm=torch.randperm(len(ids),generator=gen).numpy()
        calgroups=[]
        for idx in perm:
            group=int(groups[idx])
            if group not in calgroups and ((~np.isin(groups,calgroups+[group])).sum()>=128):
                calgroups.append(group)
        cal=torch.from_numpy(np.flatnonzero(np.isin(groups,calgroups)))
        fit=torch.from_numpy(perm[~np.isin(groups[perm],calgroups)][:128])
        assert len(fit)==128 and len(cal)>0 and set(groups[fit]).isdisjoint(groups[cal])
        raw_scores[seed]={}
        directions={}
        for mode in ('pooled','slot','mixed','frozen'):
            v=m.projector.net[-1](features(m.projector,cls[fit,:4],mode,gen))
            f=features(m.pred_proj,m.predictor(v[:,:3],act[fit,:3]),mode,gen)
            error=head(f)-v[:,1:]
            grad=error.flatten(0,1).T@f.flatten(0,1)
            directions[mode]=grad/grad.norm()
        if references:
            from prefix_reference import messages
            for mode in ('all','own','peer'):
                f,t=messages(m,cls[fit,:4],act[fit,:3],mode)
                grad=(head(f)-t).flatten(0,1).T@f.flatten(0,1)
                directions[mode]=grad/grad.norm()
        def step(mode,x):
            head.weight.copy_(weight-x*weight.norm()*directions[mode])
        def error():
            return float((m.predict(z[cal,:3],act[cal,:3])-z[cal,1:4]).square().mean())
        risks={}
        for scale in (0.,.0003,.001,.003,.01,.03):
            step('pooled',scale)
            risks[scale]=error()
        selected=min(risks,key=risks.get)
        out['runs'][str(seed)]={'fit':ids[fit].tolist(),'cal':ids[cal].tolist(),'selected':selected,'risks':risks}
        for label,x in [('calibrated',selected),('fixed',.003)]:
            raw_scores[seed][label]={'native':base}
            for mode in directions:
                step(mode,x)
                raw_scores[seed][label][mode]=score()
        head.weight.copy_(weight)
    out['panels']={}
    for tag in panels:
        out['panels'][tag]={}
        for label in ('calibrated','fixed'):
            arms=raw_scores[SEEDS[0]][label].keys()
            scores={a:[raw_scores[s][label][a][tag][1] for s in SEEDS] for a in arms}
            losses={a:torch.stack([raw_scores[s][label][a][tag][0] for s in SEEDS]).mean(0) for a in arms}
            main='own' if references else 'slot'
            out['panels'][tag][label]={ref:{'accuracy':accuracy(scores,ref)[main],
                       'mse':summarize(losses[ref]-losses[main],losses[ref])}
                       for ref in arms if ref!=main}
    stem='prefix-reference-step' if references else 'temporal-batch-step'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['panels']['natural']['calibrated']['pooled'],flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    for name in [a for a in sys.argv[1:] if not a.startswith('--')] or ('cube','reacher','pusht','tworooms'):
        run(name,'--reference' in sys.argv[1:])
