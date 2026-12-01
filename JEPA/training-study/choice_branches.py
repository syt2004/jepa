"""Replay a common prefix and six one-block continuations. Score goals taken from a third branch."""
import sys
import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE,ROOT,TASKS,model_for
from physics import environment
from task_units import native,error_units


@torch.inference_mode()
def image_distances(ys):
    """RGB L2 and inverse-Laplacian energy; same grid, same images, no learned features."""
    x=np.stack(ys).astype(np.float64)/255
    h,w=x.shape[1:3]
    spectrum=np.fft.fft2(x,axes=(1,2),norm="ortho")
    lam=4*(np.sin(np.pi*np.fft.fftfreq(h))[:,None]**2+np.sin(np.pi*np.fft.fftfreq(w))[None,:]**2)
    inv=np.zeros_like(lam)
    np.divide(1.,lam,out=inv,where=lam>0)
    def gram_distance(arr):
        arr=arr.reshape(len(x),-1)
        gram=(arr@arr.conj().T).real
        return np.maximum(gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram,0)
    return np.stack([gram_distance(x),gram_distance(spectrum*np.sqrt(inv)[None,:,:,None])])


@torch.inference_mode()
def build(task,depth=2,image_only=False,confirmation=False,capture=False,follow=False,crossed=False,order=False,external=False,shared=False,aligned=False,bank_rgb=False,image_measure=None,measure_prefix=False):
    source="segment-validation-source" if confirmation else "fresh"
    path=ROOT/task/"observations.npz" if external else HERE/f"{source}-{task}.npz"
    with np.load(path) as data:
        p=dict(data)
    if external:
        from method_pilot import panel
        assert (order or shared) and not confirmation
        seen=set()
        for folder in ("prospective","timing","replication"):
            seen.update(panel(task,ROOT/folder/task/"observations.npz")[2])
        with np.load(HERE/f"choice-branches-{task}.npz") as old:
            seen.update(old["ids"])
        groups=p["eps"]//101 if task=="pusht" else p["eps"]
        sel=np.flatnonzero(~np.isin(groups,list(seen)))
        sel=np.random.default_rng(81293).permutation(sel)[:48]
        assert len(sel)>=20 and len(set(groups[sel]))==len(sel)
        states=(2*sel[:,None]+np.arange(2)).flatten()
        p={k:(v[sel] if k in ("eps","actions","start") else v[states] if k in ("proprio","state","qpos","qvel") else v)
           for k,v in p.items() if k in ("eps","actions","start","mean","sd","proprio","state","qpos","qvel")}
    with np.load(ROOT/"prospective"/task/"observations.npz") as data:
        donors=data["actions"].reshape(-1,5,data["actions"].shape[-1])
    u=p["actions"].reshape(len(p["eps"]),5,5,-1)
    model=None if image_only else model_for(task,u.shape[-1]).eval()
    rng=np.random.default_rng(776913 if confirmation else 231029)
    indices=np.stack([rng.choice(len(donors),5,replace=False) for _ in u])
    branches=np.concatenate([u[:,depth:depth+1],donors[indices]],1)
    if shared:
        assert depth==2 and not any((image_only,capture,follow,crossed,order))
        bank=np.random.default_rng(907321).choice(len(donors),8,replace=False)
        branches=np.concatenate([u[:,depth:depth+1],np.broadcast_to(donors[bank],(len(u),8,5,u.shape[-1]))],1)
    if order:
        a,b=u[:,depth],u[:,depth+1]
        branches=np.stack([np.concatenate([a,b],1),np.concatenate([b,a],1),np.concatenate([a,b],1)],1)
    if crossed:
        baseline_name="segment-validation-branches" if confirmation else "choice-branches"
        with np.load(HERE/f"{baseline_name}-{task}.npz") as existing:
            histories=torch.from_numpy(existing["pre"]).flatten(1)
        distances=torch.cdist(histories,histories)
        distances.fill_diagonal_(torch.inf)
        mate=np.full(len(u),-1)
        for _ in range(len(u)//2):
            i,j=divmod(int(distances.argmin()),len(u))
            assert i!=j and mate[i]==mate[j]==-1
            mate[i],mate[j]=j,i
            distances[[i,j]]=torch.inf
            distances[:,[i,j]]=torch.inf
        assert np.array_equal(mate[mate],np.arange(len(u)))
        branches=np.stack([u[:,depth],u[mate,depth]],1)
    env,push=environment(task)
    pre,end,dist,metrics=[],[],[],[]
    rgb_pre,rgb_end=[],[]
    next_end,next_dist,next_rgb=[],[],[]
    order_middle,order_middle_rgb=[],[]
    if aligned:
        assert task=="reacher" and not (capture or confirmation or crossed or image_only)
        with np.load(HERE/"reacher-appearance-field.npz") as field:
            offset=field["offset"]
            fit_appearance=field["fit"]
            if not external:
                assert not set(fit_appearance)&set(p["eps"])
    def encode(images):
        batch=np.stack(images)
        if aligned:
            batch=np.clip(batch.astype(np.int16)+offset,0,255).astype(np.uint8)
        x=torch.from_numpy(batch).permute(0,3,1,2).float()/255
        if x.shape[-2:]!=(224,224):
            x=F.interpolate(x,size=(224,224),mode="bilinear",align_corners=False,antialias=True)
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        return model.encode({"pixels":x[:,None]})["emb"][:,0].numpy()
    try:
        for i,actions in enumerate(branches):
            ys,states=[],[]
            next_images,next_states=[],[]
            mid_images=[]
            for k,a in enumerate(actions):
                seed=911+i
                if task=="pusht":
                    s=p["state"][2*i].copy()
                    push.configure(env,seed,s,s[-2:])
                elif task=="tworooms":
                    env.reset(seed=seed)
                    env._set_state(p["proprio"][2*i].copy())
                    env._set_goal_state(p["proprio"][2*i+1].copy())
                else:
                    env.reset(seed=seed)
                    env.set_state(p["qpos"][2*i].copy(),p["qvel"][2*i].copy())
                    if task=="cube":
                        pos=p["qpos"][2*i+1]
                        adr=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
                        env.set_target_pos(0,pos[adr:adr+3],pos[adr+3:adr+7])
                    else:
                        env.env.task.target_qpos=None
                record=not image_only or (measure_prefix and k==0)
                observations=[env.render().copy()] if record else []
                for block in (*u[i,:depth],a):
                    pieces=(block[:3],block[3:]) if order and k==2 and len(block)==10 else (block,)
                    elapsed=0
                    for piece in pieces:
                        for act in piece:
                            obs,*_=env.step(act.astype(np.float64))
                            elapsed+=1
                            if order and len(block)==10 and elapsed==5 and k<2:
                                mid_images.append(env.render().copy())
                    if record:
                        observations.append(env.render().copy())
                if image_only:
                    if measure_prefix and k==0:
                        reference=observations[:-1]
                    if not record:
                        observations=[env.render().copy()]
                elif k==0:
                    reference=np.stack(observations[:-1])
                    pre.append(encode(observations[:-1]))
                    if capture or bank_rgb:
                        rgb_pre.append(reference)
                else:
                    np.testing.assert_array_equal(reference,np.stack(observations[:-1]))
                ys.append(observations[-1])
                if task=="pusht":
                    state=native(task,obs["state"])
                elif task=="reacher":
                    state=env.info["qpos"]
                elif task=="cube":
                    state=env._data.joint("object_joint_0").qpos[:3]
                else:
                    state=env.agent_position.numpy()
                states.append(np.asarray(state).copy())
                if follow:
                    for act in u[i,depth+1]:
                        obs,*_=env.step(act.astype(np.float64))
                    next_images.append(env.render().copy())
                    if task=="pusht":
                        state=native(task,obs["state"])
                    elif task=="reacher":
                        state=env.info["qpos"]
                    elif task=="cube":
                        state=env._data.joint("object_joint_0").qpos[:3]
                    else:
                        state=env.agent_position.numpy()
                    next_states.append(np.asarray(state).copy())
            if image_only:
                frames=reference+ys if measure_prefix else ys
                metrics.append((image_measure or image_distances)(frames))
            else:
                end.append(encode(ys))
                if order:
                    order_middle.append(encode(mid_images))
                    if capture:
                        order_middle_rgb.append(np.stack(mid_images))
                if capture or bank_rgb:
                    rgb_end.append(np.stack(ys))
            states=np.stack(states)
            dist.append(error_units(task,states[:,None],states[None,:],local=True))
            if follow:
                next_end.append(encode(next_images))
                if capture:
                    next_rgb.append(np.stack(next_images))
                s=np.stack(next_states)
                next_dist.append(error_units(task,s[:,None],s[None,:],local=True))
    finally:
        env.close()
    normalized=lambda aa:((aa-p["mean"])/p["sd"]).astype("float32").reshape(len(u),aa.shape[1],-1)
    prefix="choice-branches" if depth==2 else f"choice-depth{depth}"
    dest=HERE/f"{'segment-validation-branches' if confirmation else prefix}-{task}.npz"
    if shared:
        tag="external" if external else "repeat" if confirmation else "primary"
        if external:
            dest=HERE/f"order-external-{task}.npz"
        if aligned:
            dest=HERE/f"shared-actions-{tag}-{task}.npz"
        with np.load(dest) as original:
            if aligned:
                np.testing.assert_array_equal(original["branches"],normalized(branches))
                np.testing.assert_allclose(original["dist"],dist,rtol=1e-6,atol=1e-7)
            else:
                np.testing.assert_allclose(pre,original["pre"],rtol=3e-4,atol=2e-4)
                observed=original["middle"][:,0] if external else original["end"][:,0]
                np.testing.assert_allclose(np.stack(end)[:,0],observed,rtol=3e-4,atol=2e-4)
            ids=original["ids"]
        prefix="aligned-actions" if aligned else "shared-actions"
        if bank_rgb:
            assert aligned and external and task=="reacher"
            def adjust(images):
                return np.stack([np.clip(np.asarray(row).astype(np.int16)+offset,0,255).astype(np.uint8) for row in images])
            with np.load(HERE/f"{prefix}-{tag}-{task}.npz") as reference:
                np.testing.assert_allclose(np.stack(end),reference["end"],rtol=3e-4,atol=2e-4)
            np.savez_compressed(HERE/"reacher-aligned-fork-rgb.npz",ids=ids,pre=adjust(rgb_pre),end=adjust(rgb_end))
            return
        np.savez_compressed(HERE/f"{prefix}-{tag}-{task}.npz",ids=ids,pre=pre,end=end,dist=dist,
                            prefix=normalized(u[:,:depth]),branches=normalized(branches),bank=bank)
        return
    if order:
        if aligned:
            tag="external" if external else "primary"
            with np.load(HERE/f"order-{tag}-{task}.npz") as orig:
                ids=orig["ids"]
                np.testing.assert_array_equal(ids,p["eps"])
                np.testing.assert_allclose(orig["distance"],np.stack(dist)[:,0,1],rtol=1e-6,atol=1e-7)
            arr=np.stack(end)
            np.testing.assert_allclose(arr[:,0],arr[:,2],rtol=3e-5,atol=2e-5)
            keep=~np.isin(ids,fit_appearance)
            np.savez_compressed(HERE/f"aligned-order-{tag}-{task}.npz",ids=ids[keep],pre=np.stack(pre)[keep],end=arr[keep,:2],
                                middle=np.stack(order_middle)[keep],actions=normalized(u[:,depth:depth+2])[keep],prefix=normalized(u[:,:depth])[keep])
            return
        if external:
            ids=p["eps"]//101 if task=="pusht" else p["eps"]
        else:
            with np.load(dest) as old:
                np.testing.assert_allclose(pre,old["pre"],rtol=3e-4,atol=2e-4)
                ids=old["ids"]
        arr=np.stack(end)
        np.testing.assert_allclose(arr[:,0],arr[:,2],rtol=3e-5,atol=2e-5)
        ds=np.stack(dist)
        np.testing.assert_allclose(ds[:,0,2],0,atol=1e-6)
        if not confirmation and not external:
            with np.load(HERE/f"motion-follow-{task}.npz") as checked:
                np.testing.assert_allclose(arr[:,0],checked["end"][:,0],rtol=3e-4,atol=2e-4)
        tag="external" if external else "repeat" if confirmation else "primary"
        np.savez_compressed(HERE/f"order-{tag}-{task}.npz",ids=ids,pre=np.stack(pre),prefix=normalized(u[:,:depth]),
                            end=arr[:,:2],middle=np.stack(order_middle),distance=ds[:,0,1],
                            actions=normalized(u[:,depth:depth+2]))
        if capture:
            np.savez_compressed(HERE/f"order-rgb-{tag}-{task}.npz",ids=ids,pre=np.stack(rgb_pre),
                                middle=np.stack(order_middle_rgb),end=np.stack(rgb_end)[:,:2])
        return
    if crossed:
        with np.load(dest) as original:
            np.testing.assert_allclose(pre,original["pre"],rtol=3e-4,atol=2e-4)
            np.testing.assert_allclose(np.stack(end)[:,0],original["end"][:,0],rtol=3e-4,atol=2e-4)
            ids=original["ids"]
        prefix="crossed-repeat" if confirmation else "crossed-replay"
        np.savez_compressed(HERE/f"{prefix}-{task}.npz",ids=ids,mate=mate,other=np.stack(end)[:,1])
        return
    if follow:
        if aligned:
            dest=HERE/f"aligned-natural-{task}.npz"
        with np.load(dest) as original:
            np.testing.assert_allclose(end,original["end"],rtol=3e-4,atol=2e-4)
            np.testing.assert_allclose(dist,original["dist"],rtol=1e-6,atol=1e-7)
            ids=original["ids"]
        if capture:
            with np.load(HERE/f"motion-follow-{task}.npz") as original:
                np.testing.assert_allclose(next_end,original["end"],rtol=3e-4,atol=2e-4)
                np.testing.assert_allclose(next_dist,original["dist"],rtol=1e-6,atol=1e-7)
                np.testing.assert_array_equal(ids,original["ids"])
            np.savez_compressed(HERE/f"postponed-rgb-{task}.npz",ids=ids,pre=rgb_pre,end=next_rgb)
            return
        prefix="aligned-follow" if aligned else "motion-follow-confirm" if confirmation else "motion-follow"
        np.savez_compressed(HERE/f"{prefix}-{task}.npz",ids=ids,end=next_end,dist=next_dist,
                            action=normalized(u[:,depth+1:depth+2]))
        return
    if capture:
        with np.load(dest) as original:
            np.testing.assert_allclose(dist,original["dist"],rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(end,original["end"],rtol=3e-4,atol=2e-4)
            np.testing.assert_allclose(pre,original["pre"],rtol=3e-4,atol=2e-4)
            ids=original["ids"]
        np.savez_compressed(HERE/f"motion-rgb-{'new-' if confirmation else ''}{task}.npz",pre=rgb_pre,end=rgb_end,ids=ids)
        return
    if image_only:
        with np.load(dest) as original:
            np.testing.assert_allclose(dist,original["dist"],rtol=1e-6,atol=1e-7)
            ids=original["ids"]
        if image_measure is not None:
            return ids,np.stack(metrics)
        np.savez_compressed(HERE/f"choice-image{depth}-{task}.npz",metrics=metrics,ids=ids)
        return
    if aligned:
        with np.load(dest) as orig:
            np.testing.assert_array_equal(orig["branches"],normalized(branches))
            np.testing.assert_allclose(orig["dist"],dist,rtol=1e-6,atol=1e-7)
        dest=HERE/f"aligned-natural-{task}.npz"
    np.savez_compressed(dest,pre=pre,end=end,dist=dist,prefix=normalized(u[:,:depth]),
                        branches=normalized(branches),ids=p["eps"]//101 if task=="pusht" else p["eps"])
    print(task,len(pre),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in [v for v in sys.argv[1:] if v in TASKS] or TASKS:
        build(task,4 if "--deep" in sys.argv else 2,"--image-metric" in sys.argv,confirmation="--confirm" in sys.argv,capture="--order-rgb" in sys.argv or "--follow-rgb" in sys.argv,follow="--follow" in sys.argv or "--follow-rgb" in sys.argv,crossed="--crossed" in sys.argv,order="--order" in sys.argv,external="--external" in sys.argv,shared="--shared" in sys.argv,aligned="--aligned" in sys.argv,bank_rgb="--bank-rgb" in sys.argv)
