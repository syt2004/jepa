"""Random unfiltered clips from real Cube episodes for frozen-encoder paired training."""
import argparse
import json
import numpy as np
import torch
from method_pilot import HERE,ROOT,model_for
from data import read
from choice_pixels import images
from cube_expert_audit import load_fields


@torch.inference_mode()
def collect(begin,end,entry=False):
    starts,lens,fields=load_fields(begin,end,["action","privileged_block_0_pos","success","privileged_target_block_pos"])
    ids=np.arange(begin,end)
    rows=np.array([s+np.random.default_rng(780943+int(e)).integers(n-25) for e,s,n in zip(ids,starts,lens)])
    if entry:
        records=json.loads((HERE/"cube-expert-entry-512-1024.json").read_text())["rows"]
        by_id={r["episode"]:r["block_start"] for r in records}
        rows=starts+np.array([by_id[int(i)]-10 for i in ids])
        assert np.all(rows>=starts) and np.all(rows+25<starts+lens)
    raw,a,_,_,ep,start,_=read("cube",episode_selector=lambda _:ids,episode_limit=max(256,end),
        recorded_indices=dict(zip(ids.tolist(),rows.tolist())),pixel_offsets=np.arange(26))
    np.testing.assert_array_equal(ep,ids); np.testing.assert_array_equal(start,rows)
    ix=rows[:,None]-starts[0]+np.arange(26)
    np.testing.assert_array_equal(a,fields["action"][ix[:,:25]])
    with np.load(ROOT/"prospective/cube/observations.npz") as f:
        u=((a-f["mean"])/f["sd"]).astype(np.float32)
    m=model_for("cube",a.shape[-1]).eval()
    chunks=[m.encode({"pixels":images(x[:,None])})["emb"][:,0] for x in
        torch.from_numpy(raw.reshape(-1,224,224,3)).split(16)]
    z=torch.cat(chunks).reshape(len(ids),26,-1).numpy()
    stem="entry-clips" if entry else "clips"
    np.savez_compressed(HERE/f"cube-expert-{stem}-{begin}-{end}.npz",z=z,controls=u,
        xyz=fields["privileged_block_0_pos"][ix],success=fields["success"][ix],
        goal=fields["privileged_target_block_pos"][ix],ids=ids,rows=rows)
    print("encoded",begin,end,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    p.add_argument("--entry",action="store_true")
    args=p.parse_args();torch.set_num_threads(3);collect(args.begin,args.end,args.entry)
