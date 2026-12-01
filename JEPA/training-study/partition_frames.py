"""Check partial-control predictions against original images inside a held-out five-action block."""
import json
import sys
import numpy as np
import torch
from choice_pixels import images
from method_pilot import HERE,model_for
from partition_native import stretched
from data import read


@torch.no_grad()
def run(task):
    with np.load(HERE/f"fresh-{task}.npz") as f:
        ids=f["eps"]
        idx=f["idx"]
        checked=f["anchors"]
        cmds,mean,sd=f["actions"],f["mean"],f["sd"]
    offsets=[0,5,6,7,8,9,10]
    raw,a,_,_,e,starts,_=read(task,episode_selector=lambda _:ids,episode_limit=int(max(256,ids.max()+1)),
        recorded_indices=dict(zip(ids.tolist(),idx.tolist())),pixel_offsets=offsets)
    np.testing.assert_array_equal(e,ids)
    np.testing.assert_array_equal(starts,idx)
    np.testing.assert_array_equal(a,cmds)
    model=model_for(task,a.shape[-1]).eval()
    all_codes=[]
    for row in torch.from_numpy(raw).split(1):
        all_codes.append(model.encode({"pixels":images(row)})["emb"])
    z=torch.cat(all_codes)
    np.testing.assert_allclose(z[:,[0,1,6]].numpy(),checked[:,:3],rtol=5e-4,atol=3e-4)
    u=torch.tensor((a-mean)/sd,dtype=torch.float32).reshape(len(a),5,-1)
    h=z[:,:2]
    control=u[:,1].reshape(len(z),5,-1)
    full=model.predict(h,model.action_encoder(u[:,:2]))[:,-1]
    origin=h[:,-1]
    report={}
    for k in (1,2,3,4):
        prefix=torch.stack([u[:,0],stretched(control[:,:k])],1)
        stretched_mid=model.predict(h,model.action_encoder(prefix))[:,-1]
        partial=origin+(k/5)*(stretched_mid-origin)
        continuation=stretched(control[:,k:])
        last=model.predict(torch.cat([h,partial[:,None]],1),model.action_encoder(torch.cat([prefix,continuation[:,None]],1)))[:,-1]
        end=partial+((5-k)/5)*(last-partial)
        truth=z[:,k+1]
        target=z[:,6]
        mse=lambda v,y:(v-y).square().mean(1).tolist()
        report[str(k)]={"partial":mse(partial,truth),"copy":mse(origin,truth),"interpolation":mse(origin+(k/5)*(full-origin),truth),
                        "observed_interpolation":mse(origin+(k/5)*(target-origin),truth),"end":mse(end,target),"native":mse(full,target)}
    (HERE/f"partition-frames-{task}.json").write_text(json.dumps({"ids":ids.tolist(),"offsets":offsets,"scores":report},allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in sys.argv[1:]:
        run(t)
