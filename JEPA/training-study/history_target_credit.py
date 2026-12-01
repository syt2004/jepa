"""Let all causal contexts train forecasts but vary which ones update their visual targets."""
import json
import sys

import numpy as np
import torch

from channel_reference import prepare
from dropout_credit_pixels import setup
from method_pilot import HERE
from protected_pixels import SIGReg,images,resize
from witness_switch import pair_metrics


def objective(p,y,mode,step):
    if mode=='ordinary':
        return (p-y).square().mean()
    weights=torch.zeros((*p.shape[:2],1),device=p.device,dtype=p.dtype)
    if mode=='random':
        # Equal numbers per position, independently of minibatch order and episode identity.
        pos=(torch.arange(len(p),device=p.device)+step)%p.shape[1]
        weights[torch.arange(len(p),device=p.device),pos]=p.shape[1]
    else:
        weights[:,{'long':-1,'short':0}[mode]]=p.shape[1]
    target=y.detach()+weights*(y-y.detach())
    return (p-target).square().mean()


@torch.no_grad()
def assess(m,bank,x,u):
    m.eval()
    h,pre,menu,goals,dist=bank
    def encode(v):
        z=torch.cat([m.encode({'pixels':images(a[:,None])})['emb'][:,0]
                     for a in v.flatten(0,1).split(48)])
        return z.reshape(*v.shape[:2],-1)
    hist,y=encode(h),encode(goals)
    n,k=y.shape[:2]
    mid=m.predict(hist,m.action_encoder(pre))[:,-1:]
    ctx=torch.cat((hist,mid),1).repeat_interleave(k,0)
    ac=m.action_encoder(torch.cat((pre.repeat_interleave(k,0),menu.repeat(n,1)[:,None]),1))
    end=m.predict(ctx,ac)[:,-1].reshape_as(y)
    out={}
    for name,p in [('rollout',end),('images',y)]:
        cost=(p.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
        out[name]=pair_metrics(cost.numpy(),dist.numpy())
    e=end-y
    out['contrast_error']=(e-e.mean(1,keepdim=True)).square().mean((1,2)).tolist()
    out['contrast_energy']=(y-y.mean(1,keepdim=True)).square().mean((1,2)).tolist()
    latent=encode(x)
    ac=m.action_encoder(u)
    losses=[]
    for j in (2,3,4):
        losses.append(torch.stack([(m.predict(latent[:,j-l+1:j+1],ac[:,j-l+1:j+1])[:,-1]-latent[:,j+1])
                                   .square().mean(-1) for l in (1,2,3)],1))
    out['logged_prefix_mse']=torch.stack(losses).mean(0).tolist()
    out['logged_motion']=(latent[:,3:]-latent[:,2:-1]).square().mean((1,2)).tolist()
    return out


def encoder_objective(p,z,mode,step):
    terms=(p-z[:,1:]).square().mean(-1)
    base=terms.mean()
    if mode=='random_encoder':
        selector=(torch.arange(len(z),device=z.device)+step)%3
        chosen=terms[torch.arange(len(z),device=z.device),selector].mean()
    else:
        chosen=terms[:,0 if mode=='short_encoder' else -1].mean()
    if mode=='long_everywhere':
        return chosen
    # This VJP traverses the predictor only. All visual parameters are reached
    # through z; stopping the VJP preserves the ordinary parameter update of the reader.
    delta,=torch.autograd.grad(chosen-base,z,retain_graph=True)
    return base+((z-z.detach())*delta.detach()).sum()


def run(task,encoder=False):
    px,u,ids,test,bank=prepare(task)
    x=resize(px)
    del px
    reg=SIGReg(num_proj=128)
    seeds=(523,1537,3929,6151)
    rows={}
    for seed in seeds:
        modes=('long_encoder','short_encoder','random_encoder','long_everywhere') if encoder else (
            'ordinary','long','short','random')
        for mode in modes:
            torch.manual_seed(seed)
            m=setup(u.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed+791)
            for j in range(48):
                ix=torch.randperm(64,generator=gen)[:12]
                t=torch.randint(3,(12,1),generator=gen)+torch.arange(4)
                torch.manual_seed(50177*seed+j)
                m.train()
                data=m.encode({'pixels':images(x[ix[:,None],t]),'action':u[ix[:,None],t[:,:3]]})
                z=data['emb']
                p=m.predict(z[:,:3],data['act_emb'])
                loss=encoder_objective(p,z,mode,j) if encoder else objective(p,z[:,1:],mode,j)
                torch.manual_seed(seed*139+j)
                loss=loss+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            rows.setdefault(mode,[]).append(assess(m,bank,x[64:],u[64:]))
    out={'fit':ids[:64].tolist(),'log_holdout':ids[64:].tolist(),'branch_holdout':test.tolist(),
         'seeds':seeds,'updates':48,'rows':rows}
    stem='history-representation-credit' if encoder else 'history-target-credit'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,{m:round(100*sum(np.sum(v['rollout']['correct']) for v in vs)/
                              sum(np.sum(v['rollout']['trials']) for v in vs),2)
                for m,vs in rows.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    # Independent predictor and target tensors verify the split, including exact forward values.
    p,y=(torch.randn(12,3,7,requires_grad=True) for _ in range(2))
    base=objective(p,y,'ordinary',0)
    gp,gy=torch.autograd.grad(base,(p,y))
    for mode in ('long','short','random'):
        loss=objective(p,y,mode,0)
        torch.testing.assert_close(loss,base,rtol=0,atol=0)
        a,b=torch.autograd.grad(loss,(p,y))
        torch.testing.assert_close(a,gp,rtol=0,atol=0)
        assert (b.abs().sum(-1)>0).sum()==len(y)
        torch.testing.assert_close(b[b!=0],(3*gy)[b!=0])
    z=torch.randn(12,4,7,requires_grad=True)
    matrix=torch.randn(7,7,requires_grad=True)
    prediction=z[:,:3]@matrix
    terms=(prediction-z[:,1:]).square().mean(-1)
    ordinary,=torch.autograd.grad(terms.mean(),matrix,retain_graph=True)
    longest,=torch.autograd.grad(terms[:,-1].mean(),z,retain_graph=True)
    got_z,got_matrix=torch.autograd.grad(encoder_objective(prediction,z,'long_encoder',0),(z,matrix))
    torch.testing.assert_close(got_z,longest)
    torch.testing.assert_close(got_matrix,ordinary)
    for task in (t for t in sys.argv[1:] if not t.startswith('--')):
        run(task,'--encoder' in sys.argv)
