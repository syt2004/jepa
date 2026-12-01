"""One history-specific affine plane shared by alternative next commands."""
import json
import sys
import torch
from torch import nn
from torch.nn import functional as F

from method_pilot import HERE,SEEDS
from shared_goal_pixels import prepare,score
from protected_pixels import images,SIGReg
from spatial_reference import make_spatial,SpatialReference


class PlanePredictor(SpatialReference):
    def predict(self,emb,act_emb):
        previous=torch.cat((torch.zeros_like(act_emb[:,:1]),act_emb[:,:-1]),1)
        history=self.predictor(emb,previous)
        if self.plane_mode=='command':
            basis_input=history+act_emb
        elif self.plane_mode=='fixed':
            basis_input=torch.zeros_like(history)
        else:
            basis_input=history
        center,basis=self.pred_proj.net[:-1](torch.cat((history,basis_input),0)).chunk(2,0)
        head=self.pred_proj.net[-1]
        gates=1+self.gates(history+act_emb).tanh()
        # 48 channels express a common drift. Four groups of 36 channels
        # express four independent state-dependent directions with scalar coefficients.
        width=center.shape[-1]//4
        groups=basis[...,width:].unflatten(-1,(4,-1))
        hidden=torch.cat((center[...,:width],(groups*gates[...,None]).flatten(-2)),dim=-1)
        return emb+head(hidden)


class ShellPredictor(SpatialReference):
    def axes(self,history):
        basis=self.frame(history).unflatten(-1,tuple(self.anchor.shape))+self.anchor
        return torch.linalg.qr(basis,mode='reduced').Q

    def geometry(self,emb,act_emb,return_history=False):
        previous=torch.cat((torch.zeros_like(act_emb[:,:1]),act_emb[:,:-1]),1)
        history,command=self.predictor(torch.cat((emb,emb)),torch.cat((previous,act_emb))).chunk(2,0)
        axes=self.axes(history)
        drift,action=self.pred_proj(torch.cat((history,command))).chunk(2,0)
        def parallel(x):
            return (axes@(axes.transpose(-1,-2)@x[...,None])).squeeze(-1)
        center=emb+drift
        tangent=parallel(action)
        direction=self.direction(command)
        normal=F.normalize(direction-parallel(direction),dim=-1,eps=1e-9)
        src=command if self.plane_mode in ('free_radius','goal_free') else history
        size=self.radius(src)*(emb.shape[-1]**.5)
        if self.plane_mode=='flat':
            size=size*0.
        parts=(center,axes,tangent,size,normal)
        return (*parts,history) if return_history else parts

    def predict(self,emb,act_emb):
        center,_,tangent,size,normal=self.geometry(emb,act_emb)
        return center+tangent+size*normal


    def supervised_plane(self,z,a,pair_stride=1):
        center,_,tangent,size,normal,history=self.geometry(z[:,:-1],a,return_history=True)
        # Every pair is two observed future frames descended from this prefix.
        # Restrict the extra gradient to the frame parameters. Goals, predictor
        # features and image encoder remain free of this auxiliary gradient.
        motion=F.normalize((z[:,2:]-z[:,1:-1]).detach(),dim=-1,eps=1e-8)
        if self.plane_mode=='goal_foreign':
            motion=motion.roll(pair_stride,0)
        axes=self.axes(history[:,:-1].detach())
        coefficients=axes.transpose(-1,-2)@motion[...,None]
        missing=motion.square().sum(-1)-coefficients.square().sum((-2,-1))
        return center+tangent+size*normal,missing.mean()


def make(adim,mode):
    ref=make_spatial(adim)
    ref.pred_proj.net[1]=nn.LayerNorm(192)
    if mode in ('shell','free_radius','flat','goal_shell','goal_free','goal_foreign'):
        model=ShellPredictor(ref.encoder,ref.predictor,ref.action_encoder,ref.projector,ref.pred_proj)
        model.direction=nn.Identity()
        model.frame=nn.Linear(48,48*4)
        nn.init.normal_(model.frame.weight,std=.01)
        nn.init.zeros_(model.frame.bias)
        model.register_buffer('anchor',torch.eye(48,4))
        model.radius=nn.Linear(48,1)
        nn.init.zeros_(model.radius.weight)
        nn.init.zeros_(model.radius.bias)
    else:
        model=PlanePredictor(ref.encoder,ref.predictor,ref.action_encoder,ref.projector,ref.pred_proj)
        model.gates=nn.Linear(48,4)
    model.plane_mode=mode
    return model


def run(task,modes):
    frames,actions,ids,test,bank=prepare(task)
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+1301)
        batches=[(torch.randperm(len(frames),generator=gen)[:16],
                  torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(256)]
        for mode in modes:
            torch.manual_seed(seed)
            m=make(actions.shape[-1],mode)
            reg=SIGReg(num_proj=128)
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            for j,(ix,t) in enumerate(batches):
                m.train()
                z=m.encode({'pixels':images(frames[ix[:,None],t])})['emb']
                a=m.action_encoder(actions[ix[:,None],t[:,:3]])
                if mode.startswith('goal_'):
                    pred,alignment=m.supervised_plane(z,a)
                else:
                    pred=m.predict(z[:,:3],a)
                torch.manual_seed(seed*1103+j)
                base=(pred-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                m.pred_proj.eval()
                mid=m.predict(z[:,:2],a[:,:2])[:,-1:]
                q=m.predict(torch.cat((z[:,:2],mid),1),a)[:,-1]
                end=(q-z[:,3]).square().mean()
                loss=base+end
                if mode.startswith('goal_'):
                    loss=loss+end.detach()*alignment
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            out=dict(seed=seed,train=ids.tolist(),test=test.tolist(),scores=score(m,bank),
                     mode=mode,steps=256,parameters=sum(p.numel() for p in m.parameters()))
            (HERE/f'action-plane-pixels-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
            print(task,seed,mode,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],sys.argv[2:] or ['shared','command','fixed'])
