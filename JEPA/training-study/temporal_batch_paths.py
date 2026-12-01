"""Localize one future's effect using exactly the same unperturbed moments at both heads."""
import json
import torch
from temporal_batch_probe import collect
from method_pilot import HERE


def apply(head,x,stats=None):
    lin,bn,nonlinear,end=head.net
    v=lin(x)
    if stats is None:
        mean=v.mean((0,1))
        inv=torch.rsqrt(v.var((0,1),unbiased=False)+bn.eps)
    else:
        mean,inv=stats
    out=end(nonlinear((v-mean)*inv*bn.weight+bn.bias))
    return out,(mean,inv)


@torch.no_grad()
def run(task):
    m,cls,action,ids=collect(task)
    cases=[]
    for case in range(16):
        ix=(torch.arange(128)+case*7)%len(ids)
        seq=cls[ix,:4]
        act=action[ix,:3]
        z,enc_ref=apply(m.projector,seq)
        p,pred_ref=apply(m.pred_proj,m.predictor(z[:,:3],act))
        for t in (2,3):
            changed=seq.clone()
            changed[0,t]=cls[ix[0],t+1]
            fixed,_=apply(m.projector,changed,enc_ref)
            dynamic,_=apply(m.projector,changed)
            truth=(z[0,t]-fixed[0,t]).double()
            current=(p[0,t-1]-z[0,t]).double()
            record=dict(id=int(ids[ix[0]]),t=t,truth=float(truth.square().mean()),err=float(current.square().mean()))
            for name,zz in [('fixed',fixed),('updated',dynamic)]:
                features=m.predictor(zz[:,:3],act)
                for policy,ref in [('fixed',pred_ref),('updated',None)]:
                    q,_=apply(m.pred_proj,features,ref)
                    diff=(p[0,t-1]-q[0,t-1]).double()
                    delta_target=(z[0,t]-zz[0,t]).double()
                    record[name+'_'+policy]=dict(cross=float((diff*truth).mean()),
                        moving_cross=float((diff*delta_target).mean()),rms2=float(diff.square().mean()))
            cases.append(record)
    (HERE/f'temporal-batch-paths-{task}.json').write_text(json.dumps(cases,allow_nan=False))
    print(task,'paired paths checked',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in ('cube','reacher','pusht','tworooms'):
        run(name)
