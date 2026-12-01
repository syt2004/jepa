"""Small spatial-softmax and residual-dynamics reference for pixel pilot controls."""
from types import SimpleNamespace

import torch
from torch import nn

from protected_pixels import ARPredictor, Embedder, JEPA, MLP


class SpatialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.detectors=nn.Sequential(
            nn.Conv2d(3,32,5,stride=2,padding=2),nn.GELU(),
            nn.Conv2d(32,48,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(48,24,3,padding=1))
        axis=(torch.arange(16)+.5)/8-1
        self.register_buffer('grid',torch.cartesian_prod(axis,axis))

    def forward(self,pixels,interpolate_pos_encoding=True):
        maps=self.detectors(pixels).flatten(2)
        logits=(maps-maps.mean(-1,keepdim=True))*torch.rsqrt(maps.var(-1,keepdim=True,unbiased=False)+1e-5)
        centers=(logits.mul(3.).softmax(-1)@self.grid)*3.
        return SimpleNamespace(last_hidden_state=centers.flatten(1)[:,None])


class SpatialReference(JEPA):
    def predict(self,emb,act_emb):
        return emb+super().predict(emb,act_emb)


def make_spatial(adim):
    predictor=ARPredictor(num_frames=3,depth=2,heads=3,dim_head=16,mlp_dim=192,
                          input_dim=48,hidden_dim=48,output_dim=48)
    output=MLP(48,192,48,norm_fn=nn.BatchNorm1d)
    nn.init.zeros_(output.net[-1].weight)
    nn.init.zeros_(output.net[-1].bias)
    return SpatialReference(SpatialEncoder(),predictor,Embedder(input_dim=adim,emb_dim=48),
                            nn.Identity(),output)
