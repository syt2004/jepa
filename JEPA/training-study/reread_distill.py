"""Use the source image to select a training gradient; deployment uses the unchanged native predictor."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE,ROOT,SEEDS,model_for
from episodic_displacement import hidden
from spatial_choice import score
from visual_reread import basis,last


def run(task):
    enc,u,ids,original=torch.load(HERE/f'visual-reread-encoding-{task}.pt',weights_only=False)
    views,truth=torch.load(HERE/f'visual-reread-held-{task}.pt',weights_only=False)
    group,first,actions,goal,dist=views['fork']
    assert not set(group)&set(ids)
    with np.load(ROOT/'prospective'/task/'observations.npz') as f:
        m=model_for(task,len(f['sd'])).eval().requires_grad_(False)
    z=enc[...,:192]
    # A three-frame window starts from one observed image, matching the physical fork.
    old=z[:,:-2].flatten(0,1)
    real=z[:,1:-1].flatten(0,1)
    end=z[:,2:].flatten(0,1)
    a=m.action_encoder(u.unfold(1,2,1).transpose(2,3).flatten(0,1))
    head=m.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    feat=hidden(m,old[:,None],a[:,:1])[:,0].detach()
    observed=hidden(m,torch.stack((old,real),1),a)[:,-1].detach()
    dirs=torch.linalg.svd(basis(enc[:,:-2]).flatten(0,1).double(),full_matrices=False).Vh.float()
    n,k=actions.shape[:2]
    s=first[:,:192].repeat_interleave(k,0)
    torch.testing.assert_close(actions[:,:,0],actions[:,:1,0].expand_as(actions[:,:,0]),rtol=0,atol=0)
    ac=m.action_encoder(actions.flatten(0,1))
    shared_control=m.action_encoder(actions[:,0,:1])
    @torch.no_grad()
    def evaluate():
        mid=last(m,first[:,:192][:,None],shared_control).repeat_interleave(k,0)
        pred=last(m,torch.stack((s,mid),1),ac).reshape(n,k,-1)
        y=goal[:,:,:192]
        obs=score(pred,y,dist,'fork')
        obs['mse']=(pred-y).square().mean((1,2)).tolist()
        obs['middle_mse']=(mid.reshape(n,k,-1)-truth[:,None]).square().mean((1,2)).tolist()
        assert torch.allclose(mid.reshape(n,k,-1),mid.reshape(n,k,-1)[:,:1].expand(n,k,-1))
        return obs
    out=dict(train=ids,groups=group,native=evaluate(),seeds={})
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        batches=[4*torch.randperm(len(ids),generator=gen)[:24]+torch.randint(4,(24,),generator=gen) for _ in range(96)]
        arms={}
        for mode in ('two','image','swap'):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                mid=head(feat[ix])
                e=mid-real[ix]
                if mode=='two':
                    loss=e.square().mean()
                else:
                    ax=dirs[ix] if mode=='image' else dirs[(ix+4)%len(dirs)]
                    proj=((ax@e[:,:,None]).transpose(1,2)@ax).squeeze(1)
                    norm=e.detach().norm(dim=-1)/proj.detach().norm(dim=-1).clamp_min(1e-12)
                    loss=(norm*proj.square().mean(-1)).mean()
                next_p=m.predict(torch.stack((old[ix],mid),1),a[ix])[:,-1]
                loss=loss+(next_p-end[ix]).square().mean()+(head(observed[ix])-end[ix]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            arms[mode]=evaluate()
        out['seeds'][str(seed)]=arms
    (HERE/f'reread-distill-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'distillation',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
