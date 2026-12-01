"""Recover the original physical coordinates for the previously evaluated common-action grid."""
import json
import sys
import numpy as np
import torch

from action_interaction import shared,interaction
from method_pilot import HERE,ROOT,model_for
from physics import environment
from task_units import native,error_units


def norm_shape(d):
    flat=d.reshape(len(d),-1)
    return flat/np.maximum(np.linalg.norm(flat,axis=1,keepdims=True),1e-12)


def run(task,repeat=False,compact_blocked=None,return_images=False,plane_experiment=False,order_experiment=False,donor_offset=0,order_pixels=False,action_transform=None,return_states=False,return_continuation=False,return_order_middle=False,replay_source=None,menu_seed=70943):
    if return_order_middle:
        assert repeat and plane_experiment and order_experiment and not order_pixels
    save_pixels=compact_blocked is not None
    ids,_,_,normal,y,dist=shared(task)
    source=ROOT/task/"observations.npz" if repeat and compact_blocked is None else HERE/f"fresh-{task}.npz"
    if replay_source is not None:
        assert repeat and save_pixels and return_images
        source=replay_source
    with np.load(source) as f:
        info=dict(f)
    expected=info["eps"]//101 if task=="pusht" else info["eps"]
    if repeat:
        blocked=set(ids)
        for folder in ("prospective","timing","replication"):
            with np.load(ROOT/folder/task/"observations.npz") as f:
                blocked.update((f["eps"]//101 if task=="pusht" else f["eps"]).tolist())
        if task=="reacher":
            with np.load(HERE/"reacher-appearance-field.npz") as f:
                blocked.update(f["fit"].tolist())
        if compact_blocked is not None:
            blocked=set(compact_blocked)
            if task=="reacher":
                with np.load(HERE/"reacher-appearance-field.npz") as f:
                    blocked.update(f["fit"].tolist())
        chosen=np.random.default_rng(913742 if plane_experiment else 819743).permutation(np.flatnonzero(~np.isin(expected,list(blocked))))[:20]
        assert len(set(expected[chosen]))==len(chosen) and len(chosen)>0
        ids=expected[chosen].tolist()
        m=None if save_pixels else model_for(task,info["actions"].shape[-1]).eval()
        offset=None
        if task=="reacher":
            with np.load(HERE/"reacher-appearance-field.npz") as f:
                offset=f["offset"]
        with np.load(ROOT/"replication"/task/"observations.npz") as f:
            pool=f["actions"].reshape(-1,5,info["actions"].shape[-1])
        selected=np.random.default_rng(menu_seed).choice(len(pool),8,replace=False)
        bank=pool[selected]
    else:
        np.testing.assert_array_equal(ids,expected)
        chosen=np.arange(len(ids))
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        donors=f["actions"].reshape(-1,5,f["actions"].shape[-1])
    oldbank=donors[np.random.default_rng(907321).choice(len(donors),8,replace=False)]
    if plane_experiment:
        excluded=set(map(bytes,bank))|set(map(bytes,oldbank))
        chosen_actions=[]
        for index in np.random.default_rng(263195).permutation(len(pool)):
            key=bytes(pool[index])
            if key not in excluded:
                excluded.add(key)
                chosen_actions.append(index)
            if len(chosen_actions)==24:
                break
        assert len(chosen_actions)==24
        bank=pool[chosen_actions]
    if order_experiment:
        assert repeat and plane_experiment
        base=bank[donor_offset:donor_offset+6]
        assert len(base)==6
        if action_transform is None:
            factors=(-1.,1.) if order_pixels else (-1.,-.5,0.,.5,1.)
            bank=np.stack([(base+base[:,::-1])/2+s*(base-base[:,::-1])/2
                           for s in factors],axis=1).astype(base.dtype).reshape(-1,*base.shape[1:])
        else:
            bank=action_transform(base,info,m).reshape(-1,*base.shape[1:])
    if repeat:
        assert not set(map(bytes,bank))&set(map(bytes,oldbank))
    else:
        bank=oldbank
        np.testing.assert_allclose(((bank-info["mean"])/info["sd"]).reshape(8,-1),normal[0].numpy(),atol=1e-6)
    env,push=environment(task)
    states=[];emb=[];query_images=[];middle_images=[];goal_images=[];menu=[];later_states=[]
    try:
        for i in chosen:
            i=int(i)
            batch=[];rgb=[]
            chosen_bank=np.concatenate((info["actions"][i,10:15][None],bank)) if return_continuation else bank
            for cmd in chosen_bank:
                seed=911+i
                if task=="pusht":
                    s=info["state"][2*i].copy()
                    push.configure(env,seed,s,s[-2:])
                else:
                    env.reset(seed=seed)
                    if task=="tworooms":
                        env._set_state(info["proprio"][2*i].copy())
                        env._set_goal_state(info["proprio"][2*i+1].copy())
                    else:
                        env.set_state(info["qpos"][2*i].copy(),info["qvel"][2*i].copy())
                        if task=="cube":
                            pos=info["qpos"][2*i+1]
                            adr=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
                            env.set_target_pos(0,pos[adr:adr+3],pos[adr+3:adr+7])
                        else:
                            env.env.task.target_qpos=None
                if plane_experiment and not batch:
                    rgb.append(env.render().copy())
                for tick,a in enumerate(np.concatenate([info["actions"][i,:10],cmd])):
                    obs,*_=env.step(a.astype(np.float64))
                    if plane_experiment and tick==4 and not batch:
                        rgb.append(env.render().copy())
                    if return_order_middle and tick==9 and not batch:
                        rgb.append(env.render().copy())
                    if save_pixels and (tick==4 or (return_images and tick==9)) and not batch:
                        frame=env.render().copy()
                        if offset is not None:
                            frame=np.clip(frame.astype(np.int16)+offset,0,255).astype(np.uint8)
                        (query_images if tick==4 else middle_images).append(frame)
                if task=="pusht":
                    result=native(task,obs["state"])
                elif task=="reacher":
                    result=env.info["qpos"]
                elif task=="cube":
                    result=env._data.joint("object_joint_0").qpos[:3]
                else:
                    result=env.agent_position.numpy()
                batch.append(np.asarray(result).copy())
                if return_continuation:
                    for later_action in info["actions"][i,15:25]:
                        obs,*_=env.step(later_action.astype(np.float64))
                    if task=="pusht":
                        end_state=native(task,obs["state"])
                    elif task=="reacher":
                        end_state=env.info["qpos"]
                    elif task=="cube":
                        end_state=env._data.joint("object_joint_0").qpos[:3]
                    else:
                        end_state=env.agent_position.numpy()
                    later_states.append(np.asarray(end_state).copy())
                if repeat:
                    rgb.append(env.render().copy())
            states.append(np.stack(batch))
            if repeat:
                frames=np.stack(rgb)
                if offset is not None:
                    frames=np.clip(frames.astype(np.int16)+offset,0,255).astype(np.uint8)
                if order_pixels:
                    from protected_pixels import resize
                    emb.append(resize(torch.from_numpy(frames)))
                    continue
                if save_pixels:
                    goal_images.append(frames)
                    prefixes=np.broadcast_to(info["actions"][i,5:10],bank.shape)
                    raw=np.stack((prefixes,bank),1)
                    menu.append(((raw-info["mean"])/info["sd"]).astype(np.float32).reshape(len(bank),2,-1))
                    continue
                v=torch.from_numpy(frames).permute(0,3,1,2).float()/255
                if v.shape[-2:]!=(224,224):
                    v=torch.nn.functional.interpolate(v,(224,224),mode="bilinear",align_corners=False,antialias=True)
                v=(v-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
                with torch.no_grad():
                    emb.append(m.encode({"pixels":v[:,None]})["emb"][:,0])
    finally:
        env.close()
    states=np.stack(states)
    checked=error_units(task,states[:,:,None],states[:,None],local=True)
    if return_continuation:
        assert not repeat
        np.testing.assert_allclose(checked[:,1:,1:],dist,rtol=1e-6,atol=1e-7)
        return ids,states,np.stack(later_states).reshape(states.shape)
    if return_states:
        assert not repeat
        np.testing.assert_allclose(checked,dist,rtol=1e-6,atol=1e-7)
        return ids,states,checked
    if plane_experiment:
        all_z=torch.stack(emb)
        pre=torch.tensor((info['actions'][chosen,:10]-info['mean'])/info['sd'],dtype=torch.float32).reshape(len(chosen),2,-1)
        options=torch.tensor((bank-info['mean'])/info['sd'],dtype=torch.float32).reshape(len(bank),-1)
        if order_experiment:
            stop=3 if return_order_middle else 2
            return ids,chosen_actions[donor_offset:donor_offset+6],all_z[:,:stop],pre,options,all_z[:,stop:],states,checked
        return ids,chosen_actions,all_z[:,:2],pre,options,all_z[:,2:],checked
    if compact_blocked is not None:
        if return_images:
            return (ids,np.stack(query_images),np.stack(middle_images),np.stack(goal_images),
                    np.stack(menu),checked)
        np.savez_compressed(HERE/f"potential-test-images-{task}.npz",ids=ids,start=np.stack(query_images),
                            goal=np.stack(goal_images),actions=np.stack(menu),dist=checked)
        return
    if repeat:
        y=torch.stack(emb).double()
        dist=checked
    else:
        np.testing.assert_allclose(checked,dist,rtol=1e-6,atol=1e-7)
    # Unwrap each angle relative to the same reference branch of that start. No angle
    # subtraction across independently wrapped resets enters the within-start contrasts.
    s=states.astype(float).copy()
    if task in ("reacher","pusht"):
        sl=slice(None) if task=="reacher" else slice(4,5)
        turns=s[:,:,sl]-s[:,:1,sl]
        s[:,:,sl]=np.arctan2(np.sin(turns),np.cos(turns))
    if task=="pusht":
        s[:,:,:4]/=20
        s[:,:,4]/=(np.pi/9)
    def energies(v):
        ctr=v-v.mean(1,keepdim=True)
        return {"all":ctr.square().sum((1,2)).tolist(),"interaction":interaction(v).square().sum((1,2)).tolist()}
    ii,jj=np.triu_indices(8,1)
    phys=norm_shape(dist[:,ii,jj])
    lat=norm_shape(torch.cdist(y,y)[:,ii,jj].numpy())
    out={"ids":ids,"physical":energies(torch.from_numpy(s)),"latent":energies(y),
         "physical_shape_variation":((phys-phys.mean(0))**2).sum(1).tolist(),
         "latent_shape_variation":((lat-lat.mean(0))**2).sum(1).tolist()}
    stem="frame-repeat" if repeat else "frame-coordinates"
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,"reproduced",len(ids)*8,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    tasks=[v for v in sys.argv[1:] if not v.startswith("--")]
    if len(tasks)>1:
        # These simulators ship different versions of the same Python package.
        import subprocess
        flags=["--repeat"] if "--repeat" in sys.argv else []
        for task in tasks:
            subprocess.run([sys.executable,"-B",__file__,*flags,task],check=True)
    elif tasks:
        run(tasks[0],"--repeat" in sys.argv)
