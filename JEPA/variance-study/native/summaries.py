"""Independent checks on common image input, action alignment, and calibration gaps."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


def describe(x):
    return dict(zip(['min','p10','median','p90','max'],np.quantile(x,[0,.1,.5,.9,1]).tolist()))


here = Path(__file__).resolve().parent
source=np.load(here/'pusht_family_frames.npz')
model=np.load(here/'pusht_model_audit.npz')
pixels=source['pixels']
row=source['selected']
reset=source['reset']
first=pixels[np.searchsorted(row,reset[0,:2])]
contrast=np.minimum(255,3*np.abs(first[0].astype('int16')-first[1])).astype('uint8')
Image.fromarray(np.concatenate((first[0], first[1], contrast),axis=1)).save(here/'reset_compare.png')
table=np.load(here.parent/'pusht/expert.npz')
a, s = table['action'], table['state']
directions=a[reset][:,0].astype('float64').ravel()
next_directions=a[reset+1][:,0].astype('float64').ravel()
movement=(s[reset+1,:2]-s[reset,:2])[:,0].astype('float64').ravel()
changed,rmse,max_dev=[],[],[]
for pix in np.searchsorted(row,reset):
    diff=pixels[pix[1:]].astype('int16')-pixels[pix[0]]
    changed.extend(np.mean((diff!=0).any(-1),axis=(1,2)))
    rmse.extend(np.sqrt(np.mean(diff.astype('float64')**2,axis=(1,2,3))))
    max_dev.extend(np.abs(diff).max(axis=(1,2,3)))
controls=a[reset[:,:,None]+np.arange(25)]
rms_control=np.sqrt(np.mean((controls[:,1:]-controls[:,:1])**2,axis=(2,3)))
out=dict(compared_rgb_pairs=len(rmse),rgb_rmse_0_to_255=describe(rmse),
         different_pixel_fraction=describe(changed),max_channel_difference=describe(max_dev),
         reset_control_rms_difference=describe(rms_control),
         reset_reference_episode_first_displacement_corr_with_action_t=float(np.corrcoef(movement,directions)[0,1]),
         reset_reference_episode_first_displacement_corr_with_action_tplus1=float(np.corrcoef(movement,next_directions)[0,1]))
z=model['codes'][np.searchsorted(row,reset)].astype('float64')
out['mean_within_start_image_latent_dispersion']=float(((z-z.mean(1,keepdims=True))**2).sum(-1).mean())
summary=json.loads((here/'pusht_model_audit.json').read_text())
for horizon,idx in [(5,0),(25,4)]:
    start=model['mid']
    estimate=model['midpoint'][:,idx].astype(float)
    true=model['codes'][np.searchsorted(row,start+10+horizon)].astype(float)
    prev=model['codes'][np.searchsorted(row,start+10)].astype(float)
    feature=((estimate-prev)**2).sum(-1)
    cal=summary[f'calibration_{horizon}']
    predicted=np.array(cal['train_bin_mean'])[np.searchsorted(cal['cutoffs'],feature)]
    gap=((((estimate-true)**2).sum(-1))-predicted)[~model['calibration_train']]
    rng=np.random.default_rng(683)
    ci=np.quantile(gap[rng.choice(len(gap),(10000,len(gap)))].mean(1),[.025,.975])
    out[f'heldout_mean_residual_minus_estimate_{horizon}']=dict(mean=float(gap.mean()),ci95=ci.tolist())
(here/'push_observation_diagnostics.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
