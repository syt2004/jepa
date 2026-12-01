"""Calibrate one backward component using two equally accurate middle predictions."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from action_interaction import shared
from forecast_rotation import branch,training_data
from method_pilot import HERE, model_for


@torch.no_grad()
def arc(middle, truth, short):
    error = (middle - truth).double()
    radius = error.norm(dim=-1, keepdim=True)
    radial = F.normalize(error)
    other = F.normalize((short - truth).double())
    cosine = (radial * other).sum(-1, keepdim=True).clamp(-1, 1)
    tangent = other - cosine * radial
    sine = tangent.norm(dim=-1, keepdim=True)
    axis = F.normalize(tangent)
    valid = ((radius > 1e-7) & (sine > 1e-6) &
             ((short-truth).norm(dim=-1,keepdim=True)>1e-7))
    return radius, radial, axis, torch.atan2(sine, cosine), valid


def points(truth, geometry, fraction=1.):
    radius, radial, axis, angle, valid = geometry
    angle = fraction * angle
    center = truth + radius * angle.cos() * radial
    length = radius * angle.sin()
    delta = length * axis
    return (center + delta).to(truth), (center - delta).to(truth), length


def slope(plus, minus, target, length):
    # Difference of squared distances in float64 avoids subtracting two close MSEs.
    a,b,y = plus.double(),minus.double(),target.double()
    return ((a-b)*(a+b-2*y)).mean(-1,keepdim=True)/(2*length.clamp_min(1e-12))


def replace_component(gradient, geometry, wanted, mode):
    _, _, axis, _, valid = geometry
    local = (gradient.double()*axis).sum(-1,keepdim=True)
    change = wanted-local
    if mode == 'shuffle':
        change = change.roll(1,0)
    if mode == 'erase':
        change = -local
    return gradient + (change * axis * valid).to(gradient)


@torch.no_grad()
def attach(model,z,u,mid,mode,monitor):
    short=model.predict(z[:,1:2],u[:,1:2])[:,-1]
    geometry=arc(mid[:,0],z[:,2],short)
    plus,minus,length=points(z[:,2],geometry)
    states=torch.stack((plus,minus),1).reshape(-1,1,z.shape[-1])
    history=torch.cat((z[:,:2].repeat_interleave(2,0),states),1)
    y=model.predict(history,u.repeat_interleave(2,0))[:,-1].reshape(len(z),2,-1)
    wanted=slope(y[:,0],y[:,1],z[:,3],length)/len(z)
    def edit(g):
        old=g[:,0]
        new=replace_component(old,geometry,wanted,mode)
        monitor.append(float((new-old).norm()/old.norm().clamp_min(1e-12)))
        return new[:,None]
    mid.register_hook(edit)


@torch.no_grad()
def held_forecast(model,frames,raw):
    from protected_pixels import images
    model.eval()
    z=torch.cat([model.encode({'pixels':images(row)})['emb'] for row in frames.split(8)])
    losses=[]
    for t in range(3):
        u=model.action_encoder(raw[:,t:t+3])
        h=z[:,t:t+2]
        mid=model.predict(h,u[:,:2])[:,-1:]
        end=model.predict(torch.cat((h,mid),1),u)[:,-1]
        target=z[:,t+3]
        losses.append(torch.stack(((end-target).square().mean(-1),
                                   (target-target.mean(0)).square().mean(-1)),-1))
    return torch.stack(losses).mean(0).tolist()


def deployed(task,bank,model=None):
    ids,h,pre,options,y,physical = bank
    if model is None:
        model=model_for(task,pre.shape[-1]//5).requires_grad_(False)
    model.eval()
    with torch.no_grad():
        action = model.action_encoder(pre)
        middle = model.predict(h[:,:2],action)[:,-1]
        short = model.predict(h[:,1:2],action[:,1:2])[:,-1]
        geometry = arc(middle,h[:,2],short)
        predict = lambda z: branch(model,h,pre,options,z)
        original=predict(middle).double()
        errors, projections = {}, {}
        for fraction in (1.,.5):
            plus,minus,length=points(h[:,2],geometry,fraction)
            for side in (plus,minus):
                torch.testing.assert_close((side-h[:,2]).norm(dim=-1),(middle-h[:,2]).norm(dim=-1),
                                           rtol=2e-5,atol=1e-6)
            yp,ym = predict(plus),predict(minus)
            if fraction==1.:
                center_prediction=(yp.double()+ym.double())/2
                chord=(yp.double()-ym.double())/(2*length[:,None].clamp_min(1e-12))
            gap = slope(yp,ym,y,length[:,None]).squeeze(-1)
            projections[fraction] = gap
            errors[fraction] = gap*2*length
        base = (original-y.double()).square().mean(-1)
    direction = geometry[2].float()
    # Reverse-mode per branch, evaluated with the exact same forward model.
    local,translated,foreign,other_action,far_action = [],[],[],[],[]
    for k in range(options.shape[1]):
        m = middle.detach().requires_grad_()
        pred=branch(model,h,pre,options[:,k:k+1],m)[:,0]
        loss = (pred-y[:,k]).square().mean(-1)
        grad, = torch.autograd.grad(loss.sum(),m,retain_graph=True)
        local.append((grad*direction).sum(-1).detach())
        shifted_residual=(center_prediction[:,k]-y[:,k]).to(pred)
        shifted,=torch.autograd.grad((2*pred*shifted_residual).mean(-1).sum(),m,retain_graph=True)
        translated.append((shifted*direction).sum(-1).detach())
        wrong=(pred.detach()-y[:,k].roll(1,0)).to(pred)
        grad_wrong,=torch.autograd.grad((2*pred*wrong).mean(-1).sum(),m,retain_graph=options.shape[1]>1)
        foreign.append((grad_wrong*direction).sum(-1).detach())
        if options.shape[1]>1:
            alternatives=[j for j in range(options.shape[1]) if j!=k]
            signs=[]
            for i,j in enumerate(alternatives):
                r=(pred.detach()-y[:,j]).to(pred)
                grad_other,=torch.autograd.grad((2*pred*r).mean(-1).sum(),m,retain_graph=i+1<len(alternatives))
                signs.append((grad_other*direction).sum(-1).sign().detach())
            comparisons=torch.stack(signs,1)
            other_action.append(comparisons.mean(1))
            distances=torch.as_tensor(physical[:,k,alternatives])
            far=distances==distances.max(1,keepdim=True).values
            far_action.append((comparisons*far).sum(1)/far.sum(1))
    local = torch.stack(local,1)
    measured = projections[1.]
    result = dict(ids=[int(i) for i in ids], angle_degrees=geometry[3].rad2deg().flatten().tolist(),
                  valid=geometry[-1].sum().item(), original_error=base.mean(1).tolist())
    result['available_gap']=errors[.5].abs().mean(1).tolist()
    slopes={'two_step':local,'turn':measured,'chord_only':2*((original-y)*chord).mean(-1),
            'center_only':torch.stack(translated,1),'foreign_target':torch.stack(foreign,1)}
    for key,directional in slopes.items():
        sign=directional.sign()
        # Positive gap means the minus state is better. Score at half the measured angle.
        gap = errors[.5]
        loss = (gap.abs()-sign*gap)/2
        cross = (gap[:,None].abs()-sign[:,:,None]*gap[:,None])/2
        different = ~torch.eye(gap.shape[1],dtype=torch.bool)
        result[key]=dict(same=loss.mean(1).tolist())
        result[key]['agreement']=((sign*gap).sign().mean(1)*.5+.5).tolist()
        if different.any():
            result[key]['other']=cross[:,different].mean(1).tolist()
    for name,votes in [('other_action_target',other_action),('farthest_target',far_action)]:
        if not votes:
            continue
        vote=torch.stack(votes,1)
        gap=errors[.5]
        result[name]=dict(agreement=((1+vote*gap.sign())/2).mean(1).tolist(),
                          same=((gap.abs()-vote*gap)/2).mean(1).tolist())
    result['switch_fraction']=(local.sign()!=measured.sign()).double().mean(1).tolist()
    return result


def early(task):
    from channel_reference import prepare
    from protected_pixels import images,make_model,resize,SIGReg
    frames,raw,ids,_,_=prepare(task)
    x=resize(frames)
    del frames
    row={}
    for seed in (8011,9521):
        torch.manual_seed(seed)
        generator=torch.Generator().manual_seed(seed+137)
        model=make_model(raw.shape[-1])
        opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
        reg=SIGReg(num_proj=128)
        series={}
        for j in range(49):
            if j in (0,8,24,48):
                model.eval()
                with torch.no_grad():
                    z=torch.cat([model.encode({'pixels':images(xs)})['emb'] for xs in x[64:].split(8)])
                bank=(ids[64:],z[:,:3],raw[64:,:2],raw[64:,2:3],z[:,3:4],None)
                series[j]=deployed(task,bank,model)
            if j==48:
                break
            model.train()
            ii=torch.randperm(64,generator=generator)[:16]
            ti=torch.randint(3,(16,1),generator=generator)+torch.arange(4)
            torch.manual_seed(seed*379+j)
            z=model.encode({'pixels':images(x[ii[:,None],ti])})['emb']
            u=model.action_encoder(raw[ii[:,None],ti[:,:3]])
            p=model.predict(z[:,:3],u)
            loss=(p-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
            model.pred_proj.eval()
            mid=model.predict(z[:,:2],u[:,:2])[:,-1:]
            end=model.predict(torch.cat((z[:,:2],mid),1),u)[:,-1]
            loss=loss+(end-z[:,3]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        row[seed]=series
    (HERE/f'turn-credit-early-{task}.json').write_text(json.dumps(row,allow_nan=False))


if __name__ == '__main__':
    torch.set_num_threads(1)
    t=sys.argv[1]
    if '--early' in sys.argv:
        early(t)
        sys.exit(0)
    forks=shared(t)
    ids,z,u=training_data(t,set(forks[0]))
    logged=(ids,z[:,:3],u[:,:2],u[:,2:3],z[:,3:4],None)
    row={k:deployed(t,bank) for k,bank in [('eight',forks),('logged',logged)]}
    assert set(row['eight']['ids']).isdisjoint(row['logged']['ids'])
    (HERE/f'turn-credit-{t}.json').write_text(json.dumps(row,allow_nan=False))
