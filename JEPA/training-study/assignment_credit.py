"""One factual target per history, paired by the conditional odds of swapping two actions."""
import torch
from torch.nn import functional as F


def fit_law(raw):
    """Conditional mean of the next standardized action block given the previous one."""
    x=raw[:,:-1].flatten(0,1).double()
    y=raw[:,1:].flatten(0,1).double()
    x,y=x-x.mean(0),y-y.mean(0)
    gram=x.T@x
    eye=torch.eye(x.shape[1],dtype=x.dtype)
    coef=torch.linalg.solve(gram+.1*gram.diag().mean().clamp_min(1e-10)*eye,x.T@y)
    residual=y-x@coef
    cov=residual.T@residual/len(x)
    cov=.9*cov+.1*cov.diag().mean().clamp_min(1e-10)*eye
    return torch.linalg.solve(cov,coef.T).T


def odds(law,previous,actual,other):
    gap=(previous-previous[other]).double()@law
    logratio=(gap*(actual-actual[other]).double()).sum(-1)
    return logratio


def weights(laws,groups,previous,actions,pair):
    value=torch.zeros(len(pair),dtype=previous.dtype)
    for fold,law in enumerate(laws):
        use=groups==fold
        assert torch.equal(groups,groups[pair])
        idx=odds(law,previous,actions,pair)
        value[use]=torch.sigmoid(-idx[use]).to(value)
    return value


def predict_with_stats(net,v,stats):
    norm=net[1]
    h=F.batch_norm(v,*stats,norm.weight,norm.bias,training=False,eps=norm.eps)
    return net[3](net[2](h))


def get_stats(net):
    return tuple(x.detach().clone() for x in (net[1].running_mean,net[1].running_var))


@torch.no_grad()
def residual_reference(history,previous,actions,pair,residual,local=True):
    """Predict the nuisance residual from other pairs; the action menu is unordered."""
    blocked=torch.eye(len(pair),dtype=torch.bool,device=pair.device)
    blocked[torch.arange(len(pair),device=pair.device),pair]=True
    def scaled(distance):
        return distance/distance[~blocked].median().clamp_min(1e-8)
    action_distance=torch.cdist(actions,actions).square()
    direct=action_distance+action_distance[pair][:,pair]
    swapped=action_distance[:,pair]+action_distance[pair]
    distance=scaled(torch.minimum(direct,swapped))
    distance+=scaled(torch.cdist(history,history).square())+scaled(torch.cdist(previous,previous).square())
    logits=-distance if local else torch.zeros_like(distance)
    return logits.masked_fill(blocked,-torch.inf).softmax(1)@residual


def extra(model,z,u,weight,pair,stats,mode,raw=None):
    n=len(z)
    options=torch.stack((u[:,2],u[pair,2]),1)
    actions=torch.cat((u[:,None,:2].expand(-1,2,-1,-1),options[:,:,None]),2).flatten(0,1)
    tokens=model.predictor(z[:,:3].repeat_interleave(2,0),actions)[:,-1]
    net=model.pred_proj.net
    p=predict_with_stats(net,net[0](tokens),stats).reshape(n,2,-1)
    r=(p[:,0]-z[:,3]).detach()
    if mode in ('orthogonal','marginal'):
        r=r-residual_reference(z[:,2].detach(),raw[:,1],raw[:,2],pair,r,local=mode=='orthogonal')
    contrast=p[:,0]-p[:,1]
    if mode=='uniform':
        weight=torch.full_like(weight,.5)
    elif mode=='wrong_weight':
        # Entire pairs are permuted to preserve the weight distribution and symmetry.
        weight=weight.roll(2)
    return 2*(weight[:,None]*r*(contrast-contrast.detach())).mean()
