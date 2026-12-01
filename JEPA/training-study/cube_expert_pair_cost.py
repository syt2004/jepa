"""Score action-outcome associations using each expert trajectory's own start and actions."""
import json
import numpy as np
import torch
from cube_expert_features import HERE,ROOT,read,images,model_for,load_fields


@torch.inference_mode()
def collect():
    pairs=json.loads((HERE/"cube-expert-nearby-all.json").read_text())["independent_pairs"]
    ids=np.array([e for pair in pairs for e in pair["episodes"]])
    rows=np.array([j for pair in pairs for j in pair["rows"]])
    assert len(ids)==len(set(ids))>0
    starts,_,fields=load_fields(512,1024,["action","privileged_block_0_pos"])
    raw,act,_,_,ep,idx,_=read("cube",episode_selector=lambda _:ids,episode_limit=1024,
        pixel_offsets=np.array([0,25]),recorded_indices=dict(zip(ids.tolist(),rows.tolist())))
    np.testing.assert_array_equal(ids,ep);np.testing.assert_array_equal(rows,idx)
    np.testing.assert_array_equal(act,fields["action"][rows[:,None]-starts[0]+np.arange(25)])
    final=fields["privileged_block_0_pos"][rows-starts[0]+25].reshape(-1,2,3)
    gaps=1000*np.linalg.norm(final[:,0]-final[:,1],axis=1)
    np.testing.assert_allclose(gaps,[p["outcome_mm"] for p in pairs])
    with np.load(ROOT/"prospective/cube/observations.npz") as f:
        controls=((act-f["mean"])/f["sd"]).astype(np.float32)
    model=model_for("cube",act.shape[-1]).eval()
    zs=[model.encode({"pixels":images(x[:,None])})["emb"][:,0] for x in torch.from_numpy(raw.reshape(-1,224,224,3)).split(16)]
    np.savez_compressed(HERE/"cube-expert-nearby-features.npz",ids=ids,rows=rows,
        z=torch.cat(zs).reshape(len(ids),2,-1).numpy(),u=controls,gap=gaps)


@torch.inference_mode()
def score(model):
    with np.load(HERE/"cube-expert-nearby-features.npz") as f:
        z=torch.from_numpy(f["z"]);u=torch.from_numpy(f["u"]);ids=f["ids"];gap=f["gap"]
    first=z[:,:1]; act=model.action_encoder(u.reshape(len(z),5,-1))
    def rollout(initial):
        h=initial
        for t in range(5):
            pred=model.predict(h[:,-3:],act[:,max(0,t-2):t+1])[:,-1:]
            h=torch.cat((h,pred),1)
        return h[:,-1]
    pred=rollout(first)
    target=z[:,1].reshape(-1,2,192)
    start=first.reshape_as(target)
    def evaluate(p,target):
        dist=(p[:,:,None,:]-target[:,None,:,:]).square().sum(-1).numpy()
        right=dist.diagonal(axis1=1,axis2=2)
        # For each query goal image, compare the predicted ends of the two factual trajectories.
        wrong=dist[:,::-1,:].diagonal(axis1=1,axis2=2)
        margin=wrong-right
        both=margin.sum(1)
        return dict(per_goal=np.where(margin==0,.5,(margin>0).astype(float)).tolist(),
            paired=np.where(both==0,.5,(both>0).astype(float)).tolist(),cost=dist.tolist())
    pred=pred.reshape_as(target)
    # For the input-only sensitivity check, use the same image for both logged
    # command sequences. Only the original own-start outcomes have physical labels.
    common=[evaluate(rollout(start[:,k:k+1].expand(-1,2,-1).reshape(len(z),1,-1)).reshape_as(target),target)
        for k in (0,1)]
    return dict(ids=ids.tolist(),end_gap_mm=gap.tolist(),model=evaluate(pred,target),common_image=common,
        start_only=evaluate(start,target),centered=evaluate(pred-start,target-start),
        distance_floor=evaluate(target,target))


if __name__=="__main__":
    torch.set_num_threads(2)
    collect()
    result=score(model_for("cube",5).eval())
    print(len(result["ids"])//2,[(s,np.mean(result[s]["per_goal"])) for s in ("model","start_only","centered")])
