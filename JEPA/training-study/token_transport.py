"""Learn local transition fields in the existing LeWM visual encoder's patch space."""
import sys
import json
import numpy as np
import torch
from choice_pixels import images
from method_pilot import HERE,ROOT,model_for
from source_transport import data,fit


@torch.no_grad()
def build(task):
    with np.load(ROOT/"prospective"/task/"observations.npz") as src:
        raw_dim=len(src["sd"])
    model=model_for(task,raw_dim).eval()
    # Same orthonormal channel projection for all arms. No labels select channels.
    projection=torch.linalg.qr(torch.randn(192,8,generator=torch.Generator().manual_seed(5819))).Q
    def encode(raw):
        dims=raw.shape[:-3]
        vals=[]
        for frames in raw.reshape(-1,*raw.shape[-3:]).split(8):
            rgb=images(frames[:,None])[:,0]
            if rgb.shape[-2:]!=(224,224):
                rgb=torch.nn.functional.interpolate(rgb,(224,224),mode="bilinear",align_corners=False,antialias=True)
            tokens=model.encoder(rgb,interpolate_pos_encoding=True).last_hidden_state[:,1:]
            assert tokens.shape[1:]==(256,192)
            vals.append((tokens@projection).transpose(1,2).reshape(-1,8,16,16))
        return torch.cat(vals).reshape(*dims,8,16,16)
    return data(task,encode)


def run(task,seeds,steps):
    z,u,ids,views=build(task)
    bias=z.mean((0,1))
    scale=(z-bias).square().mean().sqrt().clamp_min(1e-8)
    # Position means and scale come only from the 64 training trajectories.
    centered={k:(groups,(h-bias)/scale,act,(y-bias)/scale,dist) for k,(groups,h,act,y,dist) in views.items()}
    uniform={k:(groups,h/scale,act,y/scale,dist) for k,(groups,h,act,y,dist) in views.items()}
    for seed in seeds:
        fit(task,seed,steps,("delta","recurrent","source"),((z-bias)/scale,u,ids,centered),"token-transport")
        fit(task,seed,steps,("source",),(z/scale,u,ids,uniform),"token-unsubtracted")


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task,[117,941],160)
