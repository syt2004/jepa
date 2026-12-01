"""Five extra logged history frames for fixed-horizon native forecasts at the recorded first entry."""
import json
import sys
import numpy as np
import torch
from cube_expert_features import HERE,ROOT,read,images,model_for,load_fields


@torch.inference_mode()
def collect(begin,end):
    ids=np.arange(begin,end)
    rec={r["episode"]:r for r in json.loads((HERE/"cube-expert-entry-512-1024.json").read_text())["rows"]}
    starts,_,fields=load_fields(begin,end,["action"])
    rows=starts+np.array([rec[int(i)]["block_start"]-15 for i in ids])
    raw,act,_,_,e,idx,_=read("cube",episode_selector=lambda _:ids,episode_limit=end,
        pixel_offsets=np.arange(6),recorded_indices=dict(zip(ids.tolist(),rows.tolist())))
    np.testing.assert_array_equal(e,ids);np.testing.assert_array_equal(idx,rows)
    np.testing.assert_array_equal(act,fields["action"][rows[:,None]-starts[0]+np.arange(25)])
    m=model_for("cube",act.shape[-1]).eval()
    zs=[m.encode({"pixels":images(v[:,None])})["emb"][:,0] for v in torch.from_numpy(raw.reshape(-1,224,224,3)).split(16)]
    with np.load(ROOT/"prospective/cube/observations.npz") as f:
        u=((act-f["mean"])/f["sd"]).astype(np.float32)
    np.savez_compressed(HERE/f"cube-expert-entry-history-{begin}-{end}.npz",ids=ids,rows=rows,
        z=torch.cat(zs).reshape(len(ids),6,-1).numpy(),u=u[:,:6])


if __name__=="__main__":
    torch.set_num_threads(2)
    collect(int(sys.argv[1]),int(sys.argv[2]))
