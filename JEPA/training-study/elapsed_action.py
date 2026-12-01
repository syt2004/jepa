"""Use an empty current interval as a history-matched reference for a latent transition."""
import torch
from torch import nn
from torch.nn import functional as F

from jepa import JEPA
from motion_predictor import MotionJEPA


def timed_actions(actions):
    # Reserve one coordinate for elapsed time. A real zero-action interval has time one.
    return torch.cat((actions[...,:-1],torch.ones_like(actions[...,-1:])),dim=-1)


def paired_modules(module,x,t):
    for layer in module.children():
        if isinstance(layer,nn.Dropout) and layer.training and layer.p:
            mask=F.dropout(torch.ones_like(x[:,:t]),layer.p,training=True)
            x=x*torch.cat((mask,mask),dim=1)
        else:
            x=layer(x)
    return x


def shared_attention(q,k,v,t,p):
    qr,qn=q.split(t,dim=2)
    kr,kn=k.split(t,dim=2)
    vr,vn=v.split(t,dim=2)
    scale=q.shape[-1]**-.5
    valid=torch.ones(t,t,device=q.device,dtype=torch.bool).tril()
    real=(qr@kr.mT)*scale
    empty=(qn@kr.mT)*scale
    delta=(qn*(kn-kr)).sum(-1)*scale
    empty=empty+torch.diag_embed(delta)
    mask=F.dropout(torch.ones_like(real),p,training=True)
    wr=real.masked_fill(~valid,-torch.inf).softmax(-1)*mask
    wn=empty.masked_fill(~valid,-torch.inf).softmax(-1)*mask
    return torch.cat((wr@vr,wn@vr+wn.diagonal(dim1=-2,dim2=-1)[...,None]*(vn-vr)),dim=2)


def packed_hidden(predictor,emb,act):
    t=emb.shape[1]
    tr=predictor.transformer
    h=tr.input_proj(predictor.dropout(emb+predictor.pos_embedding[:,:t]))
    h=torch.cat((h,h),dim=1)
    c=tr.cond_proj(torch.cat((act,torch.zeros_like(act)),dim=1))
    at=torch.arange(t,device=h.device)
    causal=at[:,None]>=at
    mask=torch.cat((torch.cat((causal,torch.zeros_like(causal)),1),
                    torch.cat((at[:,None]>at,at[:,None]==at),1)),0)
    for layer in tr.layers:
        s1,k1,g1,s2,k2,g2=layer.adaLN_modulation(c).chunk(6,dim=-1)
        attn=layer.attn
        qkv=attn.to_qkv(attn.norm(layer.norm1(h)*(1+k1)+s1))
        q,k,v=(a.unflatten(-1,(attn.heads,-1)).transpose(1,2) for a in qkv.chunk(3,-1))
        if attn.training and attn.dropout:
            out=shared_attention(q,k,v,t,attn.dropout)
        else:
            out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        h=h+g1*paired_modules(attn.to_out,out.transpose(1,2).flatten(2),t)
        h=h+g2*paired_modules(layer.mlp.net,layer.norm2(h)*(1+k2)+s2,t)
    return tr.output_proj(tr.norm(h))


class ElapsedJEPA(MotionJEPA):
    def configure(self,mode):
        if mode in ("clock","detached","original"):
            self.mode=mode
        else:
            super().configure(mode)

    def predict(self,emb,act_emb):
        if self.mode=="original":
            return JEPA.predict(self,emb,act_emb)
        tagged=timed_actions(act_emb)
        if self.mode not in ("clock","detached"):
            return super().predict(emb,tagged)
        h=packed_hidden(self.predictor,emb,tagged)
        decoded=self.pred_proj(h.flatten(0,1)).reshape(*h.shape[:2],-1)
        real,empty=decoded.chunk(2,1)
        if self.mode=="detached":
            empty=empty.detach()
        return emb+(real-empty)
