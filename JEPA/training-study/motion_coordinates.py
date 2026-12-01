"""Test a training target for compact dynamics with the native planner held fixed."""
import copy
import json
import sys

import numpy as np
import torch
from episodic_displacement import rollout
from method_pilot import HERE
from spatial_choice import build, separated, bridge, score


def include_cube(model, ids, panels):
    # Already rendered and checked against the original simulator in choice_branches.build.
    # Branch for one action, then execute a common continuation for every candidate.
    from choice_pixels import images
    from torch.nn.functional import interpolate
    with np.load(HERE/"postponed-rgb-cube.npz") as rgb, np.load(HERE/"choice-branches-cube.npz") as d, np.load(HERE/"motion-follow-cube.npz") as f:
        np.testing.assert_array_equal(d["ids"], f["ids"])
        np.testing.assert_array_equal(rgb["ids"], f["ids"])
        ix=~np.isin(d["ids"],ids)
        k=d["branches"].shape[1]
        seq=np.concatenate([np.repeat(d["prefix"][ix,None,1:2],k,axis=1),d["branches"][ix,:,None],
                            np.repeat(f["action"][ix,None],k,axis=1)],axis=2)
        basis=torch.linalg.qr(torch.randn(192,8,generator=torch.Generator().manual_seed(5819))).Q
        def encode(raw):
            parts=[]
            for frames in torch.from_numpy(raw.reshape(-1,*raw.shape[-3:])).split(8):
                x=images(frames[:,None])[:,0]
                if x.shape[-2:]!=(224,224):
                    x=interpolate(x,(224,224),mode="bilinear",align_corners=False,antialias=True)
                v=model.encoder(x,interpolate_pos_encoding=True).last_hidden_state
                parts.append(torch.cat([(v[:,1:]@basis).transpose(1,2).flatten(1),model.projector(v[:,0])],1))
            return torch.cat(parts).reshape(*raw.shape[:-3],-1)
        panels["fork"]=(d["ids"][ix].tolist(),encode(rgb["pre"][ix,1]),torch.from_numpy(seq),
                        encode(rgb["end"][ix]),f["dist"][ix])


@torch.no_grad()
def evaluate(m,panels,us,v):
    dest={}
    for tag,(_,start,u,goals,truth) in panels.items():
        p,z=separated(start)
        y,g=separated(goals)
        n,k=u.shape[:2]
        preds=[]
        for h,a in zip(z.repeat_interleave(k,0).split(32),u.flatten(0,1).split(32)):
            preds.append(rollout(m.predict,h[:,None],m.action_encoder(a))[:,-1])
        q=torch.cat(preds).reshape(n,k,-1)
        q0=(q-z[:,None])@us
        obs=(y.flatten(2)-p.flatten(1)[:,None])@v
        native=(g-z[:,None])@us
        opts={"cls":(q,g),"patch":(q0,obs),"metric":(q0,native)}
        if tag=="fork":
            opts.update(true_cls=(g,g),true_patch=(y.flatten(2),y.flatten(2)))
        dest[tag]={key:score(a,b,truth,tag) for key,(a,b) in opts.items()}
    return dest


def run(task):
    m,x,u,ids,views=build(task)
    m.eval().requires_grad_(False)
    if task=="cube":
        with torch.no_grad():
            include_cube(m,ids,views)
    assert all(set(ids).isdisjoint(p[0]) for p in views.values())
    p,z=separated(x)
    p=p.flatten(2)
    b,ridge=bridge(z,p)
    left,s,vh=torch.linalg.svd(b.double(),full_matrices=False)
    us=(left*s).float()
    v=vh.T.float()
    # Compacted costs differ from patch-space costs by a goal-specific constant.
    q=z[:8,1:3]-z[:8,:1]
    y=p[:8,4:5]-p[:8,:1]
    dense=(q@b-y).square().sum(-1)
    slim=(q@us-y@v).square().sum(-1)
    torch.testing.assert_close(dense[:,1]-dense[:,0],slim[:,1]-slim[:,0],atol=1e-2,rtol=.002)
    delta=(z[:,2:]-z[:,:-2])
    residual=(p[:,2:]-p[:,:-2])@v-delta@us
    # The inverse is damped at the mean squared singular value, set on training data only.
    back=((s/(s.square()+s.square().mean()))[:,None]*left.T).float()
    correction=residual@back
    head=m.pred_proj.net[-1]
    initial=copy.deepcopy(head.state_dict())
    result={"ids":{key:row[0] for key,row in views.items()},"train":ids,"ridge":ridge,
            "correction_relative_rms":float(correction.square().mean().sqrt()/delta.square().mean().sqrt()),
            "frozen":evaluate(m,views,us,v),"arms":{}}
    save=lambda: (HERE/f"motion-coordinates-{task}.json").write_text(json.dumps(result,allow_nan=False))
    save()
    head.requires_grad_(True)
    for seed in (117,941):
        result["arms"][str(seed)]={}
        for name in ("ordinary","motion","wrong"):
            head.load_state_dict(initial)
            opt=torch.optim.AdamW(head.parameters(),lr=3e-5,weight_decay=0.)
            rng=torch.Generator().manual_seed(seed)
            for j in range(48):
                batch=torch.randperm(len(x),generator=rng)[:16]
                t=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                h=z[batch[:,None],t]
                ac=m.action_encoder(u[batch[:,None],t[:,:3]])
                direct=m.predict(h[:,:3],ac)
                mid=m.predict(h[:,:2],ac[:,:2])[:,-1:]
                end=m.predict(torch.cat([h[:,:2],mid],1),ac)[:,-1]
                label=h[:,3]
                if name!="ordinary":
                    adj=correction[batch,t[:,1]]
                    label=label+(adj if name=="motion" else adj.roll(1,0))
                loss=(direct-h[:,1:]).square().mean()+(end-label).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            result["arms"][str(seed)][name]=evaluate(m,views,us,v)
            save()
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
