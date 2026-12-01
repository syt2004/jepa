"""Do equal physical decisions survive a change of patch origin on the same raster?"""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_plane_summary import summarize
from choice_branches import build
from goal_log_odds import rollout
from image_slice_evidence import evaluate,triples
from method_pilot import HERE,model_for
from symmetric_order_ceiling import orders,cycle_edges
from target_bisector import cost
from trace_offset import test_sets
from witness_switch import pair_metrics


VIEWS={"native":(0,0,"wrap"),"x1":(0,1,"wrap"),"x7":(0,7,"wrap"),
       "y7":(7,0,"wrap"),"xy7":(7,7,"wrap"),"x14":(0,14,"wrap"),
       "position_only":(0,7,"position"),"edge_padded":(0,7,"pad")}


class Retile:
    def __init__(self,model):
        self.model=model
        self.position=model.encoder.embeddings.position_embeddings
        self.original=self.position.detach().clone()
        self.side=model.encoder.config.patch_size
        assert self.side==14

    @torch.no_grad()
    def encode(self,frames,dy,dx,mode):
        x=torch.as_tensor(frames).permute(0,3,1,2).float()/255
        if x.shape[-2:]!=(224,224):
            x=F.interpolate(x,size=(224,224),mode="bilinear",align_corners=False,antialias=True)
        if mode=="wrap":
            x=x.roll((dy,dx),(-2,-1))
        elif mode=="pad":
            x=F.pad(x,(dx,0,dy,0),mode="replicate")[:,:,:224,:224]
        elif mode!="position":
            raise ValueError(mode)
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        pos=self.original[:,1:].reshape(1,16,16,-1)
        for j,delta in ((1,dy),(2,dx)):
            a,r=divmod(delta,self.side)
            pos=pos.roll(a,j)*(1-r/self.side)+pos.roll(a+1,j)*(r/self.side)
        self.position[:,1:].copy_(pos.flatten(1,2))
        try:
            return torch.cat([self.model.encode({"pixels":v[:,None]})["emb"][:,0] for v in x.split(12)])
        finally:
            self.position.copy_(self.original)


@torch.no_grad()
def run(task):
    tests=test_sets(task,set())
    ids,h,pre,cmd,y,physical=tests["natural"]
    model=model_for(task,cmd.shape[-1]//5).eval().requires_grad_(False)
    tile=Retile(model)
    delta=None
    if task=="reacher":
        with np.load(HERE/"reacher-appearance-field.npz") as data:
            delta=data["offset"]
    def encode(frames):
        frames=np.stack(frames)
        if delta is not None:
            frames=np.clip(frames.astype(np.int16)+delta,0,255).astype(np.uint8)
        return np.stack([tile.encode(frames,*v).numpy() for v in VIEWS.values()])
    groups,encoded=build(task,image_only=True,image_measure=encode,measure_prefix=True)
    np.testing.assert_array_equal(ids,groups)
    order=list(VIEWS)
    np.testing.assert_allclose(encoded[:,0,:3],h.numpy(),atol=3e-4,rtol=5e-4)
    np.testing.assert_allclose(encoded[:,0,3:],y.numpy(),atol=3e-4,rtol=5e-4)
    periodic=float(np.max(np.abs(encoded[:,0]-encoded[:,order.index("x14")])))
    assert periodic<.001,periodic
    np.savez_compressed(HERE/f"patch-origin-emb-{task}.npz",ids=ids,views=order,encoded=encoded)
    all_y,all_p={},{}
    for ix,name in enumerate(order):
        h1=torch.from_numpy(encoded[:,ix,:3])
        all_p[name]=rollout(model,h1,pre,cmd).double().numpy()
        all_y[name]=encoded[:,ix,3:].astype(float)
    keys=["native","x7","y7","xy7"]
    native=cost(all_p["native"],all_y["native"])
    previous=cost(all_y["native"],all_y["native"])
    i,j,g=triples(y.shape[1])
    gap=lambda c:c[:,j,g]-c[:,i,g]
    truth=np.sign(gap(physical))
    valid=np.abs(gap(physical))>.01
    ordinary=np.sign(gap(native))
    pref,_=orders(native,physical)
    cycle=np.stack([cycle_edges(x) for x in pref])
    from itertools import combinations
    pairs=list(combinations(range(y.shape[1]),2))
    a,b=[[pairs.index(tuple(sorted((int(u),int(v))))) for u,v in zip(ii,g)] for ii in (i,j)]
    persistent=(ordinary==np.sign(gap(previous)))&~(cycle[:,a,b]|cycle[:,b,a])
    base=json.loads((HERE/f"coherent-error-readout-{task}.json").read_bytes())
    assert ((ordinary!=truth)&valid&persistent).sum()==base["persistent"]
    out={"ids":ids,"periodic_embedding_max_diff":periodic,"roles":{}}
    for role in ("rollout","images","goals_only","forecasts_only"):
        P=all_y if role=="images" else all_p
        ps={k:P["native" if role=="goals_only" else k] for k in order}
        ys={k:all_y["native" if role=="forecasts_only" else k] for k in order}
        cs={k:cost(ps[k],ys[k]) for k in order}
        cs["average_cost"]=np.mean([cs[k] for k in keys],axis=0)
        cs["average_code"]=cost(np.mean([ps[k] for k in keys],0),np.mean([ys[k] for k in keys],0))
        # squared-distance bias of averaging costs rather than codes is the
        # per-candidate, per-goal variance of their relative embedding over phases.
        ds=np.stack([ps[k][:,:,None]-ys[k][:,None] for k in keys])
        np.testing.assert_allclose(cs["average_cost"]-cs["average_code"],ds.var(0).mean(-1),atol=5e-13)
        ranks={k:[pair_metrics(v,physical)] for k,v in cs.items()}
        summary=summarize(ranks,"native")
        reference=np.sign(gap(cs["native"]))
        out["roles"][role]={k:{"dual":summary[k],
               "all":evaluate(reference,truth,np.sign(gap(v)),valid,np.ones_like(valid)),
               "persistent":evaluate(reference,truth,np.sign(gap(v)),valid,persistent)}
                            for k,v in cs.items()}
    (HERE/f"patch-origin-choices-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,periodic,{k:out["roles"]["rollout"][k]["dual"] for k in ("x7","x14","average_cost","average_code")},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
