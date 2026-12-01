"""Fit the five-step equivalence loss on genuinely logged PushT action pairs."""
import json
import sys
import numpy as np
import torch

from fork_switch_fit import rollout
from goal_line_quotient import goal_loss
from method_pilot import HERE,SEEDS,model_for
from witness_switch import pair_metrics


def run(joint=False):
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        groups=f['groups']
        d=f['dist']
    splits=np.random.default_rng(2112701).permutation(len(groups))
    test,cal,fit=splits[:60],splits[60:85],splits[85:]
    m=model_for('pusht',2).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    old=head.weight.clone()
    start=z[:,:1].expand_as(z)
    # Split encoding calls by pose to keep the peak working set small.
    with torch.no_grad():
        parts=[rollout(m,s,cmd) for s,cmd in zip(start.split(12),u.split(12))]
        feat,base=[torch.cat([p[j] for p in parts]) for j in (0,1)]
    def measure(p,indices=test):
        cost=(p.double()[:,:,None]-y[indices,None].double()).square().mean(-1).numpy()
        return pair_metrics(cost,d[indices])
    out={'fit':groups[fit].tolist(),'cal':groups[cal].tolist(),'test':groups[test].tolist(),
         'native':measure(base[test]),'arms':{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        batches=[(fit[torch.randperm(len(fit),generator=gen)[:12].numpy()],
                  torch.rand(12,8,generator=gen).argsort(1)) for _ in range(128)]
        modes=('joint','point','scale','foreign','pair') if joint else ('exact','point','constraints','exact_scale','foreign_pair')
        for mode in modes:
            delta=torch.zeros_like(old,requires_grad=True)
            opt=torch.optim.AdamW([delta],lr=1e-4,weight_decay=.001)
            for ix,perm in batches:
                updated=base[ix]+feat[ix]@delta.T
                q=updated.gather(1,perm[...,None].expand_as(updated)).reshape(-1,2,updated.shape[-1])
                actual=y[ix].gather(1,perm[...,None].expand_as(updated)).reshape_as(q)
                a,b=q.unbind(1)
                ya,yb=actual.unbind(1)
                if mode=='foreign_pair':
                    b,yb=b.roll(4,0),yb.roll(4,0)
                if joint and mode!='pair':
                    from joint_goal_cost import joint_loss
                    loss=joint_loss(q.reshape_as(updated),actual.reshape_as(updated),mode)
                else:
                    loss=goal_loss(a,b,ya,yb,'exact' if mode in ('pair','foreign_pair') else mode)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                move=feat[cal]@delta.T
                alpha=((move*(y[cal]-base[cal])).sum()/move.square().sum().clamp_min(1e-12)).clamp(0,1)
                out['arms'].setdefault(mode,{})[str(seed)]={'alpha_terminal':float(alpha),
                    'terminal':measure(base[test]+alpha*(feat[test]@delta.T))}
                # Each candidate now changes every recurrent step. Tune the
                # scale on the actual five-step validation path, common loss.
                risks={}
                correct={}
                for factor in (0.,.125,.25,.5,1.):
                    head.weight.copy_(old+factor*delta)
                    p=torch.cat([rollout(m,s,c)[1] for s,c in zip(start[cal].split(12),u[cal].split(12))])
                    risks[factor]=float((p-y[cal]).square().mean())
                    correct[factor]=sum(measure(p,cal)['correct'])
                best=min(risks,key=risks.get)
                head.weight.copy_(old+best*delta)
                pred=torch.cat([rollout(m,s,c)[1] for s,c in zip(start[test].split(12),u[test].split(12))])
                out['arms'][mode][str(seed)].update(alpha_recursive=best,recursive=measure(pred))
                best_switch=max(correct,key=correct.get)
                if best_switch!=best:
                    head.weight.copy_(old+best_switch*delta)
                    pred=torch.cat([rollout(m,s,c)[1] for s,c in zip(start[test].split(12),u[test].split(12))])
                out['arms'][mode][str(seed)].update(alpha_switch=best_switch,switch=measure(pred))
                head.weight.copy_(old)
        print('logged five-step',seed,flush=True)
    name='joint-goal-logged-fit-pusht.json' if joint else 'goal-line-logged-fit-pusht.json'
    (HERE/name).write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run('--joint' in sys.argv)
