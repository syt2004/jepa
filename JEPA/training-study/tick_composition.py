"""Condition a LeWM transition on the composed affine effects of its five controls."""
import torch
from torch import nn
from spatial_reference import SpatialReference,make_spatial


def compose(first,second):
    a,b=first
    c,d=second
    return c@a,(c@b.unsqueeze(-1)).squeeze(-1)+d


class ActionBlock(nn.Module):
    def __init__(self,adim,latent,budget,mode):
        super().__init__()
        self.mode=mode
        self.channels=latent//2
        assert latent%2==0 and adim%5==0
        inp=adim if mode=='direct' else adim//5
        out=6*self.channels
        width=max(1,round((budget-out)/(inp+1+out)))
        self.read=nn.Sequential(nn.Linear(inp,width),nn.SiLU(),nn.Linear(width,out))
        self.register_buffer('identity',torch.eye(2))

    def affine(self,v,scale):
        v=self.read(v).unflatten(-1,(self.channels,6)).tanh()*scale
        return self.identity+v[...,:4].unflatten(-1,(2,2)),v[...,4:]

    def forward(self,raw):
        raw=raw.float()
        if self.mode=='direct':
            a,b=self.affine(raw,1.)
        else:
            ticks=raw.unflatten(-1,(5,-1))
            if self.mode=='scramble':
                ticks=ticks[:,:,[0,3,1,4,2]]
            a,b=self.affine(ticks,.2)
            steps=list(zip(a.unbind(2),b.unbind(2)))
            def chain(sequence):
                net=sequence[0]
                for nxt in sequence[1:]:
                    net=compose(net,nxt)
                return net
            if self.mode=='sum':
                a=self.identity+(a-self.identity).sum(2)
                b=b.sum(2)
            else:
                a,b=chain(steps)
            if self.mode=='symmetric':
                ar,br=chain(steps[::-1])
                a,b=(a+ar)/2,(b+br)/2
        return torch.cat(((a-self.identity).flatten(-2),b),-1).flatten(-2)


class TickReference(SpatialReference):
    def predict(self,emb,act_emb):
        p=act_emb.unflatten(-1,(emb.shape[-1]//2,6))
        a=p[...,:4].unflatten(-1,(2,2))
        state=emb.unflatten(-1,(emb.shape[-1]//2,2))
        act=(a@state.unsqueeze(-1)).squeeze(-1)+p[...,4:]
        return super().predict(emb,act.flatten(-2))


def make(adim,mode):
    base=make_spatial(adim)
    if mode=='ordinary':
        return base
    budget=sum(p.numel() for p in base.action_encoder.parameters())
    if mode=='full_rank':
        # Raw commands all reach the first nonlinearity. Adjust the hidden width
        # to the ordinary action encoder's parameter count.
        width=round((budget-48)/(adim+1+48))
        base.action_encoder=nn.Sequential(nn.Linear(adim,width),nn.SiLU(),nn.Linear(width,48))
        return base
    act=ActionBlock(adim,48,budget,mode)
    return TickReference(base.encoder,base.predictor,act,base.projector,base.pred_proj)
