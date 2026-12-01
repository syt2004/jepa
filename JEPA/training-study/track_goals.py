"""Measure goal switches from shared-start image points using only archived frames."""
import json
import sys
import numpy as np
from method_pilot import HERE,model_for
from choice_pixels import images
from witness_switch import pair_metrics
import torch


def distances(frames):
    sys.path.append(str(HERE.parent/"variance-study/pusht/deps"))
    import cv2
    cv2.setNumThreads(1)
    gray=[[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in traj] for traj in frames]
    corners=cv2.goodFeaturesToTrack(gray[0][0],maxCorners=100,qualityLevel=.01,minDistance=4)
    if corners is None:
        raise ValueError("No trackable points in a reset image")
    def trace(chain):
        x=corners.copy()
        ok=np.ones(len(x),bool)
        for a,b in zip(chain,chain[1:]):
            nxt,keep,_=cv2.calcOpticalFlowPyrLK(a,b,x,None,winSize=(21,21),maxLevel=3)
            back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,winSize=(21,21),maxLevel=3)
            ok &= (keep[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm((back-x)[:,0],axis=-1)<2.)
            ok &= (nxt[:,0]>=0).all(-1)&(nxt[:,0]<a.shape[0]).all(-1)
            x=nxt
        return x[:,0],ok
    controls={"tracked":gray,"direct":[[row[0],row[-1]] for row in gray],
              "wrongpath":[[row[0],*gray[(i+1)%len(gray)][1:-1],row[-1]] for i,row in enumerate(gray)]}
    coords={}
    for tag,paths in controls.items():
        xy,mask=zip(*[trace(chain) for chain in paths])
        coords[tag]=(np.stack(xy),np.stack(mask))
    result={}
    # All methods use the same points within each four-way comparison; removing
    # a lost point from every endpoint preserves a single Euclidean coordinate space.
    for tag,(xy,masks) in coords.items():
        common=masks.all(0)
        if not common.any():
            result[tag]=np.zeros((len(gray),len(gray)),dtype=np.float64)
        else:
            v=xy[:,common].astype(np.float64)
            result[tag]=((v[:,None]-v[None])**2).mean((2,3))
        result[tag+"_points"]=int(common.sum())
    raw=frames[:,-1,::4,::4].astype(np.float64)/255.
    result["pixels"]=((raw[:,None]-raw[None])**2).mean((2,3,4))
    return result


@torch.no_grad()
def main():
    with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
        raw=f["frames"]
        dist=f["dist"]
        groups=f["groups"]
    rows=[distances(group) for group in raw]
    methods={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    m=model_for("pusht",2).eval()
    end=torch.cat([m.encode({"pixels":images(torch.from_numpy(v))})["emb"] for v in np.array_split(raw[:,:,-1],len(raw))]).double()
    methods["latent"]=(end[:,:,None]-end[:,None]).square().mean(-1).numpy()
    np.savez_compressed(HERE/"tracked-goals-pusht.npz",groups=groups,**methods)
    result={"ids":groups[80:].tolist(),"arms":{},"coverage":{}}
    for key,v in methods.items():
        if key.endswith("_points"):
            result["coverage"][key]=v[80:].tolist()
        else:
            result["arms"][key]=pair_metrics(v[80:],dist[80:])
    (HERE/"tracked-goals-pusht.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
