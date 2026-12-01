"""Train a full action-conditioned visual query on 384 logged PushT trajectories."""
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from choice_pixels import images
from method_pilot import HERE, ROOT, model_for
from visual_reread import last
from witness_switch import pair_metrics


class VisualRead:
    def __init__(self, model):
        self.model=model
        self.block=model.encoder.encoder.layer[-1]
        self.att=self.block.attention.attention

    @torch.no_grad()
    def encode(self, frames):
        n=len(frames)
        # Keep only the original tokens before the final block, in half precision.
        # Each capture batch is released before the next one.
        emb=torch.empty(n,192)
        tokens=torch.empty(n,257,192,dtype=torch.float16)
        for lo in range(0,n,8):
            rgb=images(frames[lo:lo+8,None])[:,0]
            if rgb.shape[-2:]!=(224,224):
                rgb=F.interpolate(rgb,(224,224),mode='bilinear',align_corners=False,antialias=True)
            captured=[]
            handle=self.block.register_forward_pre_hook(lambda m,args: captured.append(args[0]))
            try:
                cls=self.model.encoder(rgb,interpolate_pos_encoding=True).last_hidden_state[:,0]
            finally:
                handle.remove()
            emb[lo:lo+len(rgb)]=self.model.projector(cls)
            tokens[lo:lo+len(rgb)]=captured[0]
        return emb,tokens

    def __call__(self,h,change):
        att=self.att
        h=h.float()
        x=self.block.layernorm_before(h)
        def split(v):
            return v.reshape(len(h),-1,att.num_attention_heads,att.attention_head_size).transpose(1,2)
        q=split(att.query(x[:,:1]))
        k,v=split(att.key(x)),split(att.value(x))
        q=torch.cat((q,q+split(change[:,None])),2)
        mass=(q@k.transpose(-1,-2)*att.scaling).softmax(-1)
        value=(mass@v).transpose(1,2).reshape(len(h),2,-1)
        s=h[:,:1]+self.block.attention.output.dense(value)
        s=self.block.output(self.block.intermediate(self.block.layernorm_after(s)),s)
        z=self.model.projector(self.model.encoder.layernorm(s).flatten(0,1)).reshape(len(h),2,-1)
        return z[:,1]-z[:,0]


def expanded_reacher():
    from data import read
    from action_frame_coordinates import run as render
    with np.load(HERE/'fresh-reacher.npz') as f:
        reserved=set(f['eps'])
    with np.load(HERE/'reacher-appearance-field.npz') as f:
        reserved.update(f['fit'])
    def select(lengths):
        eligible=np.flatnonzero((lengths>=26)&~np.isin(np.arange(len(lengths)),list(reserved)))
        return np.random.default_rng(870719).choice(eligible,576,replace=False)
    raw,controls,_,_,ids,_,_=read('reacher',episode_selector=select,episode_limit=768,anchor_frames=True)
    with np.load(ROOT/'prospective/reacher/observations.npz') as f:
        a=((controls-f['mean'])/f['sd']).astype(np.float32).reshape(len(ids),1,5,-1)
    group,first,_,goals,commands,dist=render('reacher',True,set(ids),return_images=True)
    assert set(group).isdisjoint(ids)
    return (torch.from_numpy(raw)[:,None],torch.from_numpy(a),ids,448,512,
            (group,torch.from_numpy(first),torch.from_numpy(commands),torch.from_numpy(goals),dist))


def run(task,scale_check=False):
    if task=='pusht':
        with np.load(HERE/'logged-forks-raw-pusht.npz') as f:
            raw=torch.from_numpy(f['frames'])
            a=torch.from_numpy(f['actions'])
            groups=f['groups']
            dist=f['dist'][80:]
        ntrain,nfit=64,80
        branch=None
    elif task=='reacher':
        raw,a,groups,ntrain,nfit,branch=expanded_reacher()
    else:
        raise ValueError(task)
    assert len(set(groups))==len(groups)
    ng,npaths,nt=raw.shape[:3]
    m=model_for(task,a.shape[-1]//5).eval().requires_grad_(False)
    read=VisualRead(m)
    # The initial images may differ across repetitions at the same physical pose.
    # Use one shared observed start for all candidate plans in the physical test.
    z,h=read.encode(raw.flatten(0,2))
    del raw
    z=z.reshape(ng,npaths,nt,192)
    h=h.reshape(ng,npaths,nt,257,192)
    src=z[:,:,:-2].reshape(-1,192)
    target=z[:,:,1:-1].reshape_as(src)
    real=z[:,:,2:].reshape_as(src)
    action=a.unfold(2,2,1).transpose(-1,-2).reshape(len(src),2,-1)
    ac=m.action_encoder(action)
    p=last(m,src[:,None],ac[:,:1])
    H=h.flatten(0,2)
    loc=torch.arange(len(H)).reshape(ng,npaths,nt)[:,:,:-2].flatten()
    group_size=npaths*(nt-2)
    train=torch.arange(ntrain*group_size)
    cal=torch.arange(ntrain*group_size,nfit*group_size)
    test=torch.arange(nfit*group_size,ng*group_size)
    feat=torch.cat((src,p-src,action[:,0]),1)
    mean,sd=feat[train].mean(0),feat[train].std(0).clamp_min(.015)
    feat=(feat-mean)/sd
    def following(here,q,aa):
        return m.predict(torch.stack((here,q),1),aa)[:,-1]
    with torch.no_grad():
        r=torch.randn(32,192,generator=torch.Generator().manual_seed(8111))
        ix=train[::len(train)//32][:32]
        # Match direct-output and visual read perturbation RMS near initialization.
        gain=float((read(H[loc[ix]],.1*r)/.1).square().mean().sqrt()/r.square().mean().sqrt())
        null=read(H[loc[ix]],torch.zeros_like(r))
        torch.testing.assert_close(null,torch.zeros_like(null),atol=1e-6,rtol=0)
    def update(model,f,tokens,mode):
        move=model(f)
        return move*gain if mode=='direct' else read(tokens,move)

    @torch.no_grad()
    def assess(model,mode,idx,strength=1.):
        errors=[]
        for ix in idx.split(48):
            q=p[ix]+strength*update(model,feat[ix],H[loc[ix]],mode)
            end=following(src[ix],q,ac[ix])
            errors.append(torch.stack(((q-target[ix]).square().mean(-1),(end-real[ix]).square().mean(-1)),1))
        return torch.cat(errors)

    if branch is None:
        phys_ids=groups[nfit:].tolist()
        start,source,commands,y=z[nfit:,0,0],h[nfit:,0,0],a[nfit:],z[nfit:,:,-1]
    else:
        phys_ids,first,commands,goals,dist=branch
        start,source=read.encode(first)
        y=read.encode(goals.flatten(0,1))[0].reshape(*goals.shape[:2],-1)

    @torch.no_grad()
    def physical(model,mode,wrong=False,strength=1.):
        count=commands.shape[1]
        init=start.repeat_interleave(count,0)
        axes=source
        if wrong:
            axes=axes.roll(1,0)
        axes=axes.repeat_interleave(count,0)
        aa=commands.flatten(0,1)
        embedded=m.action_encoder(aa)
        first=last(m,init[:,None],embedded[:,:1])
        f=(torch.cat((init,first-init,aa[:,0]),1)-mean)/sd
        changes=torch.cat([update(model,v,hv,mode) for v,hv in zip(f.split(32),axes.split(32))])
        path=torch.stack((init,first+strength*changes),1)
        for t in range(1,aa.shape[1]):
            path=torch.cat((path,last(m,path[:,-3:],embedded[:,max(0,t-2):t+1])[:,None]),1)
        q=path[:,-1].reshape_as(y)
        scores=pair_metrics((q[:,:,None]-y[:,None]).square().mean(-1).numpy(),dist)
        scores['mse']=(q-y).square().mean((1,2)).tolist()
        return scores

    out=dict(train=groups[:ntrain].tolist(),cal=groups[ntrain:nfit].tolist(),test=groups[nfit:].tolist(),
             physical=phys_ids,gain=gain,seeds={})
    for seed in ((117,) if scale_check else (117,941,2027)):
        gen=torch.Generator().manual_seed(seed)
        batches=[torch.randperm(len(train),generator=gen)[:24] for j in range(192)]
        row={}
        for mode in (('direct','image') if scale_check else ('direct','image','foreign')):
            model=nn.Linear(feat.shape[1],192)
            nn.init.zeros_(model.weight)
            nn.init.zeros_(model.bias)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
            best=None
            for j in range(193):
                if scale_check and j in (12,48,96,192):
                    with torch.no_grad():
                        for strength in (0.,.03125,.125,.5,1.):
                            val=float(assess(model,mode,cal,strength).sum(1).mean())
                            if best is None or val<best[0]:
                                best=val,j,{k:v.detach().clone() for k,v in model.state_dict().items()},strength
                if not scale_check and j in (0,48,96,192):
                    # Foreign-image arm must also be calibrated with foreign images.
                    if mode=='foreign':
                        with torch.no_grad():
                            e=[]
                            for ix in cal.split(48):
                                other=ntrain*group_size+(ix-ntrain*group_size+group_size)%len(cal)
                                q=p[ix]+update(model,feat[ix],H[loc[other]],mode)
                                end=following(src[ix],q,ac[ix])
                                e.append((q-target[ix]).square().mean(-1)+(end-real[ix]).square().mean(-1))
                            val=float(torch.cat(e).mean())
                    else:
                        val=float(assess(model,mode,cal).sum(1).mean())
                    if best is None or val<best[0]:
                        best=val,j,{k:v.detach().clone() for k,v in model.state_dict().items()}
                if j==192:
                    break
                ix=batches[j]
                other=(ix+group_size)%len(train) if mode=='foreign' else ix
                q=p[ix]+update(model,feat[ix],H[loc[other]],mode)
                end=following(src[ix],q,ac[ix])
                loss=(q-target[ix]).square().mean()+(end-real[ix]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if scale_check:
                fixed=physical(model,mode)
                wrong_fixed=physical(model,mode,True)
                model.load_state_dict(best[2])
                row[mode]=dict(step=best[1],strength=best[3],cal=best[0],fixed=fixed,fixed_swapped=wrong_fixed,
                               physical=physical(model,mode,strength=best[3]),
                               switched=physical(model,mode,True,best[3]),
                               factual=assess(model,mode,test,best[3]).reshape(ng-nfit,group_size,2).mean(1).tolist())
                continue
            model.load_state_dict(best[2])
            row[mode]=dict(step=best[1],cal=best[0],physical=physical(model,mode,mode=='foreign'),
                           switched=physical(model,mode,mode!='foreign'))
            if mode!='foreign':
                row[mode]['factual']=assess(model,mode,test).reshape(ng-nfit,group_size,2).mean(1).tolist()
        out['seeds'][str(seed)]=row
        stem='reread-logged-scale' if scale_check else 'reread-logged'
        (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
        print('logged',seed,flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    run(sys.argv[1] if len(sys.argv)>1 else 'pusht','--scale' in sys.argv)
