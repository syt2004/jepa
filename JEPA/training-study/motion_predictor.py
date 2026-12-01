"""Compare residual forecasts at equal initial persistence with and without a live zero-block reference."""
from copy import deepcopy

import torch
from torch import nn
from jepa import JEPA


class MotionJEPA(JEPA):
    def configure(self,mode):
        self.mode=mode
        if mode not in ("residual","zero_head","live","frozen","native"):
            raise ValueError(mode)
        if self.predictor.dropout.p!=0:
            raise ValueError("The two reference paths require the same positional input.")
        if mode=="zero_head":
            nn.init.zeros_(self.pred_proj.net[-1].weight)
            nn.init.zeros_(self.pred_proj.net[-1].bias)
        elif mode=="frozen":
            self.register_buffer("initial_position",self.predictor.pos_embedding.detach().clone())
            tr=self.predictor.transformer
            self.initial_path=deepcopy(nn.Sequential(tr.input_proj,tr.norm,tr.output_proj)).requires_grad_(False)
            self.initial_readout=deepcopy(self.pred_proj).requires_grad_(False)

    def predict(self,emb,act_emb):
        if self.mode in ("native","residual","zero_head"):
            out=super().predict(emb,act_emb)
            return out if self.mode=="native" else emb+out
        action_hidden=self.predictor(emb,act_emb)
        if self.mode=="live":
            tr=self.predictor.transformer
            x=emb+self.predictor.pos_embedding[:,:emb.shape[1]]
            base=tr.output_proj(tr.norm(tr.input_proj(x)))
            joined=torch.cat([action_hidden,base])
            decoded=self.pred_proj(joined.flatten(0,1)).reshape_as(joined)
            after,before=decoded.chunk(2,dim=0)
        else:
            x=emb+self.initial_position[:,:emb.shape[1]]
            base=self.initial_path(x)
            before=self.initial_readout(base.flatten(0,1)).reshape_as(emb)
            after=self.pred_proj(action_hidden.flatten(0,1)).reshape_as(emb)
        return emb+(after-before)
