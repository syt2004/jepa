"""Separate information in a logged next command from its effect on the future."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE,ROOT,model_for,panel


def windows(z,u):
    # Each example has two observed states, two past commands and a next command.
    return tuple(torch.stack([v[:,j:j+3] for j in range(3)],1) for v in (z,u))


def features(z,u):
    hist=[z[...,1,:],z[...,1,:]-z[...,0,:],u[...,:2,:].flatten(-2)]
    return [v.flatten(0,1).double() for v in hist],u[...,2,:].flatten(0,1).double()


class Fit:
    def __init__(self,h,a):
        self.means=[v.mean(0) for v in h]
        self.scales=[(v-m).square().sum(1).mean().sqrt().clamp_min(1e-8) for v,m in zip(h,self.means)]
        X=self.design(h)
        G=X@X.T
        reg=.03*G.diag().mean().clamp_min(1e-12)
        # Residual maker for ridge regression with an unpenalized intercept.
        identity=torch.eye(len(X),dtype=X.dtype)
        self.resid=reg*torch.linalg.solve(G+reg*identity,identity)
        self.ridge_operator=X.T@self.resid/reg
        self.mean_a=a.mean(0)
        ac=a-self.mean_a
        self.pred_a=self.ridge_operator@ac
        r=self.resid@ac
        gram=ac.T@r
        penalty=.1*gram.diag().mean().clamp_min(1e-12)
        self.left=torch.linalg.solve(gram+penalty*torch.eye(len(gram),dtype=gram.dtype),r.T)
        self.left-=self.left.mean(1,keepdim=True)

    def design(self,h):
        return torch.cat([(v-m)/s for v,m,s in zip(h,self.means,self.scales)],1)

    def mappings(self,h,a):
        x=self.design(h)
        return x@self.ridge_operator+1/self.left.shape[1],a-self.mean_a-x@self.pred_a


def fold_maps(h,a,seed,per_group=3,calibrate=False):
    n=len(a)//per_group
    assert n*per_group==len(a)
    episodes=torch.randperm(n,generator=torch.Generator().manual_seed(seed+481))
    groups=torch.arange(len(a)).reshape(n,per_group)
    out=[]
    folds=episodes.tensor_split(4)
    for j,test in enumerate(folds):
        q=groups[test].flatten()
        cal=folds[(j+1)%4]
        exclude=torch.cat((test,cal)) if calibrate else test
        tr=groups[~torch.isin(torch.arange(n),exclude)].flatten()
        fit=Fit([v[tr] for v in h],a[tr])
        _,innovation=fit.mappings([v[q] for v in h],a[q])
        extra=()
        if calibrate:
            cv=groups[cal].flatten()
            base,cv_action=fit.mappings([v[cv] for v in h],a[cv])
            extra=(cv,base.float(),cv_action.float())
        out.append((tr,q,innovation.float(),fit.left.float(),*extra))
    return out


def correction(maps,v,model_residual=False):
    out=torch.zeros_like(v)
    for tr,q,innovation,left,*cal in maps:
        coef=left@v[tr]
        scale=1.
        if cal:
            cv,base,action=cal
            d=action@coef
            reference=v[cv] if model_residual else v[cv]-base@v[tr]
            scale=((reference*d).sum()/d.square().sum().clamp_min(1e-15)).clamp(0.,1.)
        out[q]=scale*(innovation@coef)
    return out


def adjusted_loss(model,history,target,a,p,q,shift,mode):
    with torch.no_grad():
        lifted=torch.cat((history,(p+shift)[:,None]),1)
        adjustment=model.predict(lifted,a)[:,-1]-q.detach()
        if mode=='reverse':
            adjustment=-adjustment
        elif mode=='wrong':
            adjustment=adjustment.roll(1,0)
    return (q-(target-adjustment)).square().mean()


def conditional_loss(model,z,a,p,q,shift,mode):
    return adjusted_loss(model,z[:,:2],z[:,3],a,p,q,shift,mode)


def push_maps(raw,actions,seed,calibrate):
    from protected_pixels import images
    flat=raw.flatten(0,1)
    px=torch.cat([torch.nn.functional.adaptive_avg_pool2d(images(v).flatten(0,1),(6,6))
                  for v in flat.split(16)]).reshape(*flat.shape[:2],-1)
    cmd=actions.flatten(0,1)
    h=[px[:,:3].flatten(0,1).double(),cmd[:,:3].flatten(0,1).double()]
    return fold_maps(h,cmd[:,1:4].flatten(0,1).double(),seed,18,calibrate)


def raw_maps(raw,u,seed,calibrate=False):
    from protected_pixels import images
    px=images(raw).flatten(0,1)
    small=torch.nn.functional.adaptive_avg_pool2d(px,(6,6)).reshape(*raw.shape[:2],-1)
    z,cmd=windows(small,u)
    return fold_maps(*features(z,cmd),seed,calibrate=calibrate)


@torch.no_grad()
def model_errors(model,z,u,first):
    # The intermediate target of each window precedes the future action.
    ac=model.action_encoder(u)
    errors=[]
    for j in range(3):
        h=z[:,j:j+first+1]
        cmd=ac[:,j:j+first+1]
        p=torch.cat([model.predict(x,c)[:,-1] for x,c in zip(h.split(64),cmd.split(64))])
        errors.append(z[:,j+first+1]-p)
    return torch.stack(errors,1).flatten(0,1)


@torch.no_grad()
def pixel_correction(model,raw,maps,first=1,u=None):
    from protected_pixels import images
    model.eval()
    z=torch.cat([model.encode({'pixels':images(v)})['emb'] for v in raw.split(16)])
    with torch.no_grad():
        motion=(z[:,first+1:first+4]-z[:,first:first+3]).flatten(0,1) if u is None else model_errors(model,z,u,first)
        out=correction(maps,motion,model_residual=u is not None).reshape(len(z),3,-1)
    model.train()
    return out


@torch.no_grad()
def native(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([r[i] for r in parts]) for i in (0,1))
    ids=np.concatenate([r[2] for r in parts])
    sz,su=windows(z,u)
    h,a=features(sz,su)
    value=(sz[:,:,2]-sz[:,:,1]).flatten(0,1).double()
    fit=Fit(h,a)
    model=model_for(task,u.shape[-1]//5).eval()
    R=model_errors(model,z,u,1).double()
    # Select one scalar only on out-of-fold ordinary training episodes.
    idx=torch.arange(len(a)).reshape(-1,3)
    groups=torch.randperm(len(idx),generator=torch.Generator().manual_seed(7061))
    projection,power=0.,0.
    r_projection,r_power=0.,0.
    for fold in groups.tensor_split(4):
        q=idx[fold].flatten()
        tr=idx[~torch.isin(torch.arange(len(idx)),fold)].flatten()
        f=Fit([v[tr] for v in h],a[tr])
        intercept,action=f.mappings([v[q] for v in h],a[q])
        d=action@(f.left@value[tr])
        projection+=float(((value[q]-intercept@value[tr])*d).sum())
        power+=float(d.square().sum())
        dr=action@(f.left@R[tr])
        r_projection+=float((R[q]*dr).sum())
        r_power+=float(dr.square().sum())
    scale=float(np.clip(projection/max(power,1e-16),0.,1.))
    r_scale=float(np.clip(r_projection/max(r_power,1e-16),0.,1.))
    # Positive control: add known information about the actual middle to
    # command coordinates. Training and test share the training-derived axes.
    past_train,_=fit.mappings(h,a)
    residual=value-past_train@value
    _,_,axes=torch.linalg.svd(residual,full_matrices=False)
    axes=axes[:a.shape[1]].T
    unit=(residual@axes).std(0).clamp_min(1e-9)
    strength=a.std(0).clamp_min(1e-5)
    injected=a+residual@axes/unit*strength
    injected_fit=Fit(h,injected)
    zt,ut,nt=panel(task,HERE/f'fresh-{task}.npz')
    mz,mu=windows(zt,ut)
    name='aligned-natural' if task=='reacher' else 'choice-branches'
    with np.load(HERE/f'{name}-{task}.npz') as f:
        pre,prev,act,goals=[torch.from_numpy(f[k]) for k in ('pre','prefix','branches','end')]
        physical=f['dist']
        nb=f['ids']
    assert set(ids).isdisjoint(nt) and set(ids).isdisjoint(nb)
    n,k=act.shape[:2]
    fb=pre[:,None].expand(-1,k,-1,-1)
    ab=torch.cat((prev[:,None].expand(-1,k,-1,-1),act[:,:,None]),2)
    result=dict(train=ids.tolist(),test=nt.tolist(),branches=nb.tolist(),scale=scale,r_scale=r_scale)
    for key,states,actions in [('logged',mz,mu),('fork',fb,ab)]:
        hh,aa=features(states,actions)
        base,innov=fit.mappings(hh,aa)
        diff=(innov@fit.left)@value
        target=(states[:,:,2]-states[:,:,1]).flatten(0,1)
        err=(base@value-target).reshape(*states.shape[:2],-1)
        delta=diff.reshape_as(err)
        flat=states.flatten(0,1)
        ac=model.action_encoder(actions.flatten(0,1))
        predict=lambda h,a:torch.cat([model.predict(x,c)[:,-1] for x,c in zip(h.split(64),a.split(64))])
        p=predict(flat[:,:2],ac[:,:2])
        dr=(innov@(fit.left@R)).float()*r_scale
        rr=(p-flat[:,2]).reshape_as(states[:,:,2])
        dr_matrix=dr.reshape_as(rr)
        raw_mse=lambda x:(x[:,1:] if key=='fork' else x).square().mean((1,2)).tolist()
        truth=zt[:,3:6] if key=='logged' else goals
        ahead={}
        for mode,middle in [('ordinary',p),('plus',p+scale*diff.float()),('residual',p+dr),('minus',p-scale*diff.float()),
                            ('true',flat[:,2])]:
            pred=predict(torch.cat((flat[:,:2],middle[:,None]),1),ac).reshape_as(truth)
            err_z=(pred-truth).square()
            if key=='fork':
                from witness_switch import pair_metrics
                cost=(pred.double()[:,:,None]-truth.double()[:,None]).square().mean(-1)
                ahead[mode]=pair_metrics(cost.numpy(),physical)
                err_z=err_z[:,1:]
            else:
                ahead[mode]={}
            ahead[mode]['mse']=err_z.mean((1,2)).tolist()
        _,positive=injected_fit.mappings(hh,aa+(target-base@value)@axes/unit*strength)
        injected_delta=(positive@(injected_fit.left@value)).reshape_as(err)
        if key=='fork':
            # Remove the reference branch; each remaining candidate starts after the same middle.
            err,delta,injected_delta=err[:,1:],delta[:,1:],injected_delta[:,1:]
        result[key]={m:((err+v).square().mean((1,2))).tolist() for m,v in
                     [('past',0),('feedback',delta),('calibrated',scale*delta),('injected',injected_delta),
                      ('reversed',-delta),('foreign',delta.roll(1,0))]}
        result[key]['shift']=delta.square().mean((1,2)).tolist()
        result[key]['within']=(delta-delta.mean(1,keepdim=True)).square().mean((1,2)).tolist()
        # Equal-weight expected per-episode loss across all nonidentity cyclic
        # reassignments. The same offset moves all windows of one episode together.
        n_units=len(delta)
        other_mean=(delta.sum(0,keepdim=True)-delta)/(n_units-1)
        other_power=(delta.square().sum(0,keepdim=True)-delta.square())/(n_units-1)
        expected=err.square()+2*scale*err*other_mean+scale**2*other_power
        result[key]['permuted_calibrated']=expected.mean((1,2)).tolist()
        result[key]['ahead']=ahead
        result[key]['middle_native']={'ordinary':raw_mse(rr),'residual':raw_mse(rr+dr_matrix),
                                      'motion':raw_mse(rr+scale*diff.reshape_as(rr))}
    (HERE/f'feedback-probe-{task}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        native(task)
