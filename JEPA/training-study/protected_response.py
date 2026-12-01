"""Train against forecast errors while protecting directions that a past control can produce."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from episodic_displacement import hidden
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from witness_switch import pair_metrics


@torch.no_grad()
def predict(model,h,u):
    return torch.cat([model.predict(x,model.action_encoder(a))[:,-1]
                      for x,a in zip(h.split(96),u.split(96))])


@torch.no_grad()
def axes(model,h,u):
    cols=[]
    for j in range(u.shape[-1]):
        perturb=torch.zeros_like(u)
        perturb[:,-1,j]=.125
        cols.append((predict(model,h,u+perturb)-predict(model,h,u-perturb))/.25)
    _,s,v=torch.linalg.svd(torch.stack(cols,1).double(),full_matrices=False)
    captured=s.square().cumsum(1)-s.square()
    mask=captured<.99*s.square().sum(1,keepdim=True)
    return v.float(),mask


def project(v,ax,mask):
    coeff=(ax@v.unsqueeze(-1)).squeeze(-1)*mask
    return (coeff[:,None]@ax).squeeze(1)


def physical(task,exclude):
    first='aligned-natural' if task=='reacher' else 'choice-branches'
    follow='aligned-follow' if task=='reacher' else 'motion-follow'
    with np.load(HERE/f'{first}-{task}.npz') as a,np.load(HERE/f'{follow}-{task}.npz') as b:
        np.testing.assert_array_equal(a['ids'],b['ids'])
        assert set(a['ids']).isdisjoint(exclude)
        return (a['ids'].tolist(),*(torch.from_numpy(a[k]) for k in ('pre','prefix','branches','end')),
                torch.from_numpy(b['action']),torch.from_numpy(b['end']),b['dist'])


def run(task,transfer=False):
    sets=[panel(task,ROOT/name/task/'observations.npz') for name in ('prospective','timing','replication')]
    z,raw=(torch.cat([v[j] for v in sets]) for j in (0,1))
    ids=np.concatenate([v[2] for v in sets])
    assert len(set(ids))==len(ids)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    layer=m.pred_proj.net[-1]
    init={k:v.clone() for k,v in layer.state_dict().items()}
    a=m.action_encoder(u)
    clean_feat=hidden(m,x[:,:3],a).detach()
    if transfer:
        from command_transfer import quartet
        quartet_features=[v.float() for v in quartet(m,x[:,:2],u,x[:,2])[0]]
    e=(layer(clean_feat[:,1])-x[:,2]).detach()
    ax,mask=axes(m,x[:,:2],u[:,:2])
    signal=project(e,ax,mask)
    noise=e-signal
    torch.testing.assert_close((signal*noise).sum(-1),torch.zeros(len(e)),atol=5e-5,rtol=1e-4)
    def unit(v):
        return F.normalize(v,dim=-1,eps=1e-10)*e.norm(dim=-1,keepdim=True)
    with torch.no_grad():
        wrong=project(e,ax.roll(3,0),mask)
        # The clean label and base model's error are fixed. All nonzero perturbations
        # have the same per-example magnitude, including the foreign-span control.
        directions={'protected':unit(noise),'whole':e,'inside':unit(signal),'foreign':unit(e-wrong)}
        odd={}
        for key,d in directions.items():
            plus=hidden(m,torch.cat((x[:,:2],(x[:,2]+d)[:,None]),1),a)[:,-1]
            minus=hidden(m,torch.cat((x[:,:2],(x[:,2]-d)[:,None]),1),a)[:,-1]
            odd[key]=(plus-minus)/2
    groups,pre,prev,options,mid,following,y,dist=physical(task,set(ids))
    n,k=options.shape[:2]
    past=pre[:,None].expand(n,k,3,-1).flatten(0,1)
    seq=torch.cat((prev[:,None].expand(n,k,2,-1),options[:,:,None]),2).flatten(0,1)
    nxt=torch.cat((seq[:,1:],following.repeat_interleave(k,0)),1)
    next_ac=m.action_encoder(nxt)
    base_mid=predict(m,past,seq)
    # Span from the first actually executed control; all the other actions are held out.
    first_ax,first_mask=axes(m,pre,seq.reshape(n,k,3,-1)[:,0])
    true_change=(mid[:,1:]-mid[:,:1]).reshape(-1,mid.shape[-1])
    def capture(matrix):
        c=project(true_change,matrix.repeat_interleave(k-1,0),first_mask.repeat_interleave(k-1,0))
        return c.reshape(n,k-1,-1).square().sum((1,2)).tolist()
    @torch.no_grad()
    def evaluate():
        p=predict(m,past,seq)
        def read(mid):
            h=torch.cat((past[:,1:],mid.reshape(n*k,1,-1)),1)
            return torch.cat([m.predict(v,w)[:,-1] for v,w in zip(h.split(96),next_ac.split(96))]).reshape_as(y)
        pred,ref=read(p),read(mid)
        c=(pred.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
        scores=pair_metrics(c.numpy(),dist)
        scores['mse']=(pred-y).square().mean((1,2)).tolist()
        scores['propagated']=(pred-ref).square().mean((1,2)).tolist()
        scores['response_mse']=((pred-pred.mean(1,keepdim=True))-(y-y.mean(1,keepdim=True))).square().mean((1,2)).tolist()
        scores['teacher_response_mse']=((ref-ref.mean(1,keepdim=True))-(y-y.mean(1,keepdim=True))).square().mean((1,2)).tolist()
        # Repeat with the identical original intermediate error in all training arms.
        scores['fixed_propagated']=(read(base_mid)-ref).square().mean((1,2)).tolist()
        return scores
    out=dict(task=task,train=ids.tolist(),test=groups,native=evaluate(),rank=mask.sum(1).tolist(),
             projected=signal.square().sum(-1).tolist(),error=e.square().sum(-1).tolist(),
             captured=capture(first_ax),wrong_captured=capture(first_ax.roll(1,0)),
             real_energy=true_change.reshape(n,k-1,-1).square().sum((1,2)).tolist(),seeds={})
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed)
        batches=[3*torch.randperm(len(ids),generator=rng)[:24]+torch.randint(3,(24,),generator=rng)
                 for step in range(96)]
        row={}
        modes=('two','command','state') if transfer else ('two','whole','protected','inside','foreign')
        for mode in modes:
            layer.load_state_dict(init)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                one=layer(clean_feat[ix])
                h=torch.cat((x[ix,:2],one[:,1:2]),1)
                end=m.predict(h,a[ix])[:,-1]
                loss=(one-x[ix,1:]).square().mean()+(end-x[ix,3]).square().mean()
                if transfer:
                    pp,pm,mp,mm=[layer(v[ix]) for v in quartet_features]
                    labels=(mm,pp) if mode=='command' else (pp,mm)
                    target=torch.cat(labels).detach()
                    loss=loss+float(mode!='two')*(torch.cat((pm,mp))-target).square().mean()
                elif mode!='two':
                    loss=loss+F.linear(odd[mode][ix],layer.weight).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            row[mode]=evaluate()
        out['seeds'][str(seed)]=row
    stem='command-direct' if transfer else 'protected-response'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'finished',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--transfer' in sys.argv[2:])
