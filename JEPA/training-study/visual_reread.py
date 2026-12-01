"""Can dynamics recover an early error by asking a different question of the observed image?"""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from choice_pixels import images
from method_pilot import HERE, ROOT, SEEDS, model_for
from source_transport import data
from spatial_choice import score


class SourceReader:
    def __init__(self, model):
        self.model = model
        self.rank = 8
        self.probes = torch.randn(self.rank, 192, generator=torch.Generator().manual_seed(27631))

    @torch.no_grad()
    def __call__(self, raw):
        model = self.model
        block = model.encoder.encoder.layer[-1]
        att = block.attention.attention
        rows = []
        for batch in raw.reshape(-1,*raw.shape[-3:]).split(8):
            rgb = images(batch[:,None])[:,0]
            if rgb.shape[-2:] != (224,224):
                rgb = F.interpolate(rgb,(224,224),mode='bilinear',align_corners=False,antialias=True)
            captured = []
            handle = block.register_forward_pre_hook(lambda m,args: captured.append(args[0]))
            try:
                cls = model.encoder(rgb,interpolate_pos_encoding=True).last_hidden_state[:,0]
            finally:
                handle.remove()
            z = model.projector(cls)
            h = captured[0]
            n,t,d = h.shape
            norm = block.layernorm_before(h)
            def heads(tensor):
                return tensor.reshape(n,-1,att.num_attention_heads,att.attention_head_size).transpose(1,2)
            k, v = heads(att.key(norm)),heads(att.value(norm))
            q = heads(att.query(norm[:,:1]))
            probes = self.probes.reshape(self.rank,att.num_attention_heads,-1).transpose(0,1)
            dq = torch.cat((torch.zeros_like(probes[:,:1]),.25*probes,-.25*probes),1)
            weights = ((q+dq)@k.transpose(-1,-2)*att.scaling).softmax(-1)
            pooled = (weights@v).transpose(1,2).reshape(n,-1,d)
            state = h[:,:1]+block.attention.output.dense(pooled)
            state = block.output(block.intermediate(block.layernorm_after(state)),state)
            answer = model.projector(model.encoder.layernorm(state).reshape(-1,d)).reshape(n,-1,d)
            torch.testing.assert_close(answer[:,0],z,atol=1e-4,rtol=1e-4)
            plus,minus = answer[:,1:].chunk(2,1)
            rows.append(torch.cat((z,((plus-minus)/.5).flatten(1)),1))
        return torch.cat(rows).reshape(*raw.shape[:-3],-1)


def basis(encoded):
    return encoded[...,192:].reshape(*encoded.shape[:-1],8,192)


def ridge(x,y,reg):
    x,y=x.double(),y.double()
    mu,avg=x.mean(0),y.mean(0)
    x=x-mu
    u,s,v=torch.linalg.svd(x,full_matrices=False)
    w=v.T@((s/(s.square()+reg*s.square().sum()/len(x)))[:,None]*(u.T@(y-avg)))
    return w,avg-mu@w


@torch.no_grad()
def last(m,h,a):
    return torch.cat([m.predict(x,b)[:,-1] for x,b in zip(h.split(64),a.split(64))])


@torch.no_grad()
def run(task, cache, confirm=False, measure=False):
    with np.load(ROOT/'prospective'/task/'observations.npz') as config:
        m=model_for(task,len(config['sd'])).eval().requires_grad_(False)
    path=HERE/f'visual-reread-encoding-{task}.pt'
    if path.exists():
        enc,act,ids,views=torch.load(path,weights_only=False)
    else:
        enc,act,ids,views=data(task,SourceReader(m))
        torch.save((enc,act,ids,views),path)
    if cache:
        print(task,'encoded',path.stat().st_size,flush=True)
        return
    ids=np.asarray(ids)
    assert len(set(ids))==len(ids) and all(set(ids).isdisjoint(v[0]) for v in views.values())
    truth_middle=None
    if confirm or measure:
        from action_frame_coordinates import run as render
        blocked=set(ids)
        for panel in views.values():
            blocked.update(panel[0])
        held_path=HERE/f'visual-reread-held-{task}.pt'
        if held_path.exists():
            views,truth_middle=torch.load(held_path,weights_only=False)
        else:
            group,first,middle,goals,actions,dist=render(task,True,blocked,return_images=True)
            encode=SourceReader(m)
            views={'fork':(group,encode(torch.from_numpy(first)),torch.from_numpy(actions),
                           encode(torch.from_numpy(goals)),dist)}
            truth_middle=encode(torch.from_numpy(middle))[:,:192]
            torch.save((views,truth_middle),held_path)
        assert not blocked.intersection(views['fork'][0])
    source=enc[:,:-2].flatten(0,1)
    groups=np.repeat(ids,enc.shape[1]-2)
    z=source[:,:192]
    target=enc[:,1:-1,:192].flatten(0,1)
    future=enc[:,2:,:192].flatten(0,1)
    cmd=act.unfold(1,2,1).transpose(2,3).flatten(0,1)
    ac=m.action_encoder(cmd)
    p=last(m,z[:,None],ac[:,:1])
    def reader(z,p,ac):
        return last(m,torch.stack((z,p),1),ac)
    end=reader(z,p,ac)
    out=dict(train=ids.tolist(),tests={k:v[0] for k,v in views.items()},seeds={})
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(ids)
        fit,cal=[np.flatnonzero(np.isin(groups,g)) for g in (order[:48],order[48:])]
        mu=z[fit].mean(0)
        pc=torch.linalg.svd((z[fit]-mu).double(),full_matrices=False).Vh[:24].T.float()
        def inputs(s,a):
            return torch.cat(((s-mu)@pc,a),-1)
        raw=inputs(z,cmd[:,0])
        sc=raw[fit].square().mean(0).sqrt().clamp_min(.01)
        def feature(s,a):
            v=(inputs(s,a)/sc).double()
            return torch.cat((v,torch.ones(len(v),1)),1)
        X=feature(z,cmd[:,0])
        ww,bb=ridge(z[fit],source[fit,192:],.1)
        avg=basis(source[fit]).mean(0)
        w_direct,b_direct=ridge(X[fit],(target-p)[fit],.1)
        direct_axes=torch.linalg.svd(X[fit]@w_direct+b_direct,full_matrices=False).Vh[:8].float()
        def space(obs,mode):
            actual=basis(obs)
            if mode=='image':
                return actual
            if mode=='global':
                return avg.expand_as(actual)
            if mode=='cls':
                return (obs[:,:192].double()@ww+bb).float().reshape_as(actual)
            if mode=='swap':
                return actual.roll(1,0)
            if mode=='direct':
                return direct_axes.expand_as(actual)
            raise ValueError(mode)
        row={}
        modes=('paired','unpaired','generic','no_read','wrong_write') if measure else ('image','cls','global','swap','direct')
        def polar(v):
            u,_,vh=torch.linalg.svd(v.double(),full_matrices=False)
            return (u@vh).float()
        for mode in modes:
            key={'paired':'image','unpaired':'image','generic':'direct','no_read':'image','wrong_write':'swap'}.get(mode,mode)
            D=space(source,key).clone()
            if key=='swap':
                for subset in (fit,cal):
                    D[subset]=basis(source[subset]).roll(enc.shape[1]-2,0)
            scale=D[fit].square().sum(-1).mean(0).sqrt().clamp_min(1e-7)
            D=polar(D) if measure else D/scale[None,:,None]
            X=feature(z,cmd[:,0])
            if measure:
                # All arms keep identical observation/action features and eight measurement slots.
                # The treatment changes only the coordinate system used to read the proposed move.
                read=D.clone()
                if mode=='unpaired':
                    for subset in (fit,cal):
                        read[subset]=D[subset].roll(enc.shape[1]-2,0)
                if mode=='wrong_write':
                    read=polar(basis(source))
                sensed=(read@(p-z)[:,:,None]).squeeze(-1).double()
                if mode=='no_read':
                    sensed=(direct_axes@(p-z)[:,:,None]).squeeze(-1).double()
                sens_scale=sensed[fit].square().mean(0).sqrt().clamp_min(.001)
                X=torch.cat((X,sensed/sens_scale),1)
            err=(target-p).double()
            residual=(future-end).double()
            deriv=[]
            radius=.05*err[fit].square().sum(1).mean().sqrt().float()
            for vec in D.unbind(1):
                plus=reader(z,p+radius*vec,ac)
                minus=reader(z,p-radius*vec,ac)
                deriv.append(((plus-minus)/(2*radius)).double())
            A=torch.stack(deriv,1)
            B=D.double()
            gram=(A@A.transpose(1,2)+B@B.transpose(1,2))[fit]
            rhs=((A@residual[:,:,None]+B@err[:,:,None]).squeeze(-1))[fit]
            cross=torch.einsum('bi,bk->ik',X[fit],rhs).flatten()
            normal=torch.einsum('bi,bj,bkl->ikjl',X[fit],X[fit],gram).reshape(len(cross),len(cross))
            eig,U=torch.linalg.eigh((normal+normal.T)/2)
            regscale=normal.diagonal().mean().clamp_min(1e-12)
            def shift(feat,d,w):
                return ((feat@w).float()[:,:,None]*d).sum(1)
            options=[]
            for lam in (.01,.1,1.,10.,100.,float('inf')):
                w=(U@((U.T@cross)/(eig.clamp_min(0)+lam*regscale))).reshape(X.shape[1],8)
                q=p[cal]+shift(X[cal],D[cal],w)
                e2=reader(z[cal],q,ac[cal])
                loss=float((q-target[cal]).square().mean()+(e2-future[cal]).square().mean())
                options.append((loss,str(lam),w))
            loss,lam,w=min(options,key=lambda tup:tup[0])
            scores={}
            for tag,(test_ids,frame,actions,goal,truth) in views.items():
                n,k=actions.shape[:2]
                flat=actions.flatten(0,1)
                a=m.action_encoder(flat)
                s=frame[:,:192].repeat_interleave(k,0)
                p0=last(m,s[:,None],a[:,:1])
                initial_dirs=space(frame,key)
                initial_dirs=polar(initial_dirs) if measure else initial_dirs/scale[None,:,None]
                dirs=initial_dirs.repeat_interleave(k,0)
                f=feature(s,flat[:,0])
                if measure:
                    read=initial_dirs
                    if mode=='unpaired':
                        read=read.roll(1,0)
                    if mode=='wrong_write':
                        read=polar(basis(frame))
                    if mode=='no_read':
                        read=direct_axes.expand_as(read)
                    sensed=(read.repeat_interleave(k,0)@(p0-s)[:,:,None]).squeeze(-1)
                    f=torch.cat((f,sensed.double()/sens_scale),1)
                q=p0+shift(f,dirs,w)
                y=goal[:,:,:192]
                choices=[('corrected',q),('original',p0)]
                if truth_middle is not None:
                    true=truth_middle.repeat_interleave(k,0)
                    axis=torch.linalg.svd(dirs.double(),full_matrices=False).Vh
                    er=(true-p0).double()
                    projected=((axis@er[:,:,None]).transpose(1,2)@axis).squeeze(1).float()
                    choices.extend([('oracle_span',p0+projected),('oracle_full',true)])
                for label,first in choices:
                    seq=torch.stack((s,first),1)
                    for t in range(1,a.shape[1]):
                        seq=torch.cat((seq,last(m,seq[:,-3:],a[:,max(0,t-2):t+1])[:,None]),1)
                    score_row=score(seq[:,-1].reshape(n,k,-1),y,truth,tag)
                    if tag=='fork':
                        score_row['mse']=(seq[:,-1].reshape(n,k,-1)-y).square().mean((1,2)).tolist()
                    if truth_middle is not None:
                        score_row['middle_mse']=(first-true).reshape(n,k,-1).square().mean((1,2)).tolist()
                    scores.setdefault(label,{})[tag]=score_row
            row[mode]=dict(lam=lam,cal_loss=loss,tests=scores)
        out['seeds'][str(seed)]=row
    stem='visual-reread-measure' if measure else 'visual-reread-confirm' if confirm else 'visual-reread'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+')
    parser.add_argument('--cache',action='store_true')
    parser.add_argument('--confirm',action='store_true')
    parser.add_argument('--measure',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    for task in args.tasks:
        run(task,args.cache,args.confirm,args.measure)
