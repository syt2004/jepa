"""Per-query BN references excluding only those entries downstream of the target time."""
import torch
from torch.nn import functional as F


def moments(bank, index, keep, mode):
    v=bank.double()
    n,t,_=v.shape
    total=v.sum((0,1))
    square=v.square().sum((0,1))
    if mode=='all':
        mu=total[None]/(n*t)
        return mu,(square[None]/(n*t)-mu.square()).clamp_min(0)
    donor=index if mode=='own' else (index+1)%n
    block=v[donor,keep:]
    count=n*t-(t-keep)
    mu=(total-block.sum(1))/count
    return mu,((square-block.square().sum(1))/count-mu.square()).clamp_min(0)


def normalize_with(v,stats,bn):
    mu,var=stats
    return ((v-mu[:,None].to(v))*torch.rsqrt(var[:,None].to(v)+bn.eps))*bn.weight+bn.bias


def messages(model,cls,acts,mode):
    """Frozen normalization in the reference pass cuts indirect cross-trajectory dependence."""
    n=len(cls)
    a,bn,act,last=model.projector.net
    enc_bank=a(cls)
    with torch.no_grad():
        fixed=F.batch_norm(enc_bank.flatten(0,1),bn.running_mean,bn.running_var,bn.weight,bn.bias,
                          training=False,eps=bn.eps).reshape_as(enc_bank)
        fixed_z=last(act(fixed))
        pred_layer,pbn,pact,_=model.pred_proj.net
        pred_bank=pred_layer(model.predictor(fixed_z[:,:3],acts[:,:3]))
    src=torch.arange(n)
    features,targets=[],[]
    for pos in range(3):
        # Input slots through pos are known, and the forecast head at pos is also known.
        z=last(act(normalize_with(enc_bank[:,:pos+2],moments(enc_bank,src,pos+1,mode),bn)))
        raw=pred_layer(model.predictor(z[:,:pos+1],acts[:,:pos+1]))[:,-1:]
        feat=pact(normalize_with(raw,moments(pred_bank,src,pos+1,mode),pbn))
        features.append(feat[:,0])
        targets.append(z[:,-1])
    return torch.stack(features,1),torch.stack(targets,1)
