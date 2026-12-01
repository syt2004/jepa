"""At identical commands the true action contrast is exactly zero at any fixed starting state."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from bracket_actions import bracket, reset
from bracket_physics import delta, endpoint
from choice_pixels import images
from method_pilot import HERE, ROOT, model_for
from physics import environment


@torch.no_grad()
def run(task):
    env, push = environment(task)
    offset = None
    if task == 'reacher':
        with np.load(HERE/'reacher-appearance-field.npz') as f:
            offset = f['offset']
    original = json.loads((HERE/f'bracket-actions-{task}.json').read_bytes())
    result = {}
    try:
        for tag, path in [('original', ROOT/'prospective'/task/'observations.npz'), ('fresh', HERE/f'fresh-{task}.npz')]:
            query = original[tag]['ids']
            with np.load(path) as f:
                ids = f['eps']//101 if task == 'pusht' else f['eps']
                which = [np.flatnonzero(ids == q).item() for q in query]
                cmds = f['actions'].reshape(len(ids),5,5,-1)
                states = {k:f[k] for k in ('qpos','qvel','state','proprio') if k in f.files}
            model = model_for(task,cmds.shape[-1]).eval()
            phys, latent = [], []
            for i in which:
                reset(task,env,push,states,i)
                rgb, values = [], []
                # Identical first five ticks as the factual clip. Replace the next
                # three blocks by its middle block, including its within-block order.
                for j in (0,2,2,2):
                    for tick in cmds[i,j]:
                        obs,*_ = env.step(tick.astype(np.float64))
                    rgb.append(env.render().copy())
                    values.append(endpoint(task,env,obs))
                movement = delta(task,np.stack(values[1:]),np.stack(values[:-1]))
                err = movement[1]-(movement[0]+movement[2])/2
                phys.append(float(err@err))
                rgb = np.stack(rgb)
                if offset is not None:
                    rgb = np.clip(rgb.astype(np.int16)+offset,0,255).astype(np.uint8)
                px = images(torch.from_numpy(rgb)[:,None])[:,0]
                if px.shape[-2:]!=(224,224):
                    px=F.interpolate(px,(224,224),mode='bilinear',align_corners=False,antialias=True)
                z=model.encode({'pixels':px[:,None]})['emb'][:,0].double()
                e=bracket((z[1:]-z[:-1])[None])[0]
                latent.append(float(e@e))
            result[tag]=dict(ids=query,physical=phys,latent=latent)
    finally:
        env.close()
    (HERE/f'bracket-null-{task}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
