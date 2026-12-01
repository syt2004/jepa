"""Refit one shared LeWM readout with matched writer/reader histories and ordinary log controls."""
import torch
from torch.nn.functional import pad
from episodic_displacement import hidden
from protected_pixels import images
from shared_goal_pixels import score


@torch.no_grad()
def check(model,raw,u,bank,seed):
    model.eval()
    z=torch.cat([model.encode({'pixels':images(v)})['emb'] for v in raw.split(16)])
    actions=model.action_encoder(u)
    order=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed+497))
    fit,cal=order[:288],order[288:]
    results={}
    head=model.pred_proj.net[-1]
    def key(h,a):
        return pad(hidden(model,h,a)[:,-1],(0,1),value=1)
    for length in (2,3):
        data={}
        for subset,idx in [('fit',fit),('cal',cal)]:
            fields=[]
            for t in range(3):
                past=z[idx,t:t+2]
                a=actions[idx,t:t+3]
                k=key(past,a[:,:2])
                p=model.predict(past,a[:,:2])[:,-1]
                context=torch.cat((past,p[:,None]),1)[:,-length:]
                ac=a[:,-length:]
                r=key(context,ac)
                q=model.predict(context,ac)[:,-1]
                others=[]
                for shift in (2,4,6):
                    other=torch.cat((ac[:,:-1],ac[:,-1:].roll(shift,0)),1)
                    others.append(key(context,other)-r)
                fields.append((k,z[idx,t+2]-p,r,z[idx,t+3]-q,torch.stack(others,1),
                               past,a,p,z[idx,t+3]))
            data[subset]=[torch.cat(v) for v in zip(*fields)]
        w,ew,r,er,contrast,*_=data['fit']
        w,ew,r,er,contrast=(a.double() for a in (w,ew,r,er,contrast.flatten(0,1)))
        gram=w.T@w
        rhs=w.T@ew
        gram_r=r.T@r
        rhs_r=r.T@er
        guard=contrast.T@contrast
        guard*=gram.trace()/guard.trace().clamp_min(1e-14)
        skew=guard.clone()
        skew[:-1,:-1]=guard[:-1,:-1].roll((1,1),(0,1))
        I=torch.eye(len(gram),dtype=gram.dtype)
        I[-1,-1]=0
        cw,ce,_,_,_,past,ac,mid,goal=data['cal']
        baseline=score(model,bank,reader_history=length)
        out={'native':baseline}
        for mode in ('writer','joint','guard','wrong_guard','joint_guard'):
            best=float('inf')
            for ridge in (.003,.03,.3):
                mat=gram+ridge*gram.diag().mean()*I
                target=rhs
                if mode.startswith('joint'):
                    mat=mat+gram_r
                    target=target+rhs_r
                if mode.endswith('guard'):
                    mat=mat+(skew if mode=='wrong_guard' else guard)
                beta=torch.linalg.solve(mat,target).float()
                for factor in (0.,.5,1.):
                    B=factor*beta
                    p=mid+cw@B
                    context=torch.cat((past,p[:,None]),1)[:,-length:]
                    kk=key(context,ac[:,-length:])
                    pred=p+kk[:,:-1]@head.weight.T+head.bias+kk@B
                    # Select solely on factual validation transitions. Each
                    # method is allowed the same zero change and ridge grid.
                    loss=float(((cw@B-ce).square().mean()+(pred-goal).square().mean()))
                    if loss<best:
                        best=loss
                        setting=[ridge,factor]
                        update=(B[:-1].T.contiguous(),B[-1].contiguous())
            row={'setting':setting,'cal_mse_sum':best}
            for role,writer,reader in [('writer',True,False),('reader',False,True),('shared',True,True)]:
                row[role]=score(model,bank,update,writer,reader,reader_history=length)
            out[mode]=row
        results[str(length)]=out
    from shared_state_calibration import probe
    results['past_only']=probe(model,raw,u,bank,seed,matched=True)
    return results
