"""Matched Cube controls with exchanged first moves and identical endpoint supervision under prefix relabeling."""
import argparse
import json
import numpy as np
import torch
from method_pilot import HERE, ROOT, model_for
from physics import environment


def encode(model, frames):
    px = torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255
    if px.shape[-2:] != (224,224):
        px = torch.nn.functional.interpolate(px,(224,224),mode="bilinear",align_corners=False,antialias=True)
    px = (px-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    return model.encode({"pixels":px[:,None]})["emb"][:,0]


@torch.inference_mode()
def run(begin,end):
    with np.load(ROOT/"cube/observations.npz") as data:
        ids,actions,q,v,mean,sd=[data[key] for key in ("eps","actions","qpos","qvel","mean","sd")]
    m=model_for("cube",actions.shape[-1]).eval()
    env,_=environment("cube")
    rows=[]
    features=[]
    try:
        for i in range(begin,end):
            axis=i%2
            # The last three commands are identical. Preserve the logged gripper command.
            hold=np.zeros_like(actions[i,10])
            hold[4]=actions[i,10,4]
            u=np.tile(hold,(2,5,1))
            u[0,:2,axis]=[1,-1]
            u[1,:2,axis]=[-1,1]
            np.testing.assert_array_equal(u[0,[1,0,2,3,4]],u[1])
            xyz=[]; frames=[]; histories=[]
            for variant in u:
                env.reset(seed=911+i)
                env.set_state(q[2*i].copy(),v[2*i].copy())
                env.set_target_pos(0,q[2*i+1,-7:-4],q[2*i+1,-4:])
                history=[env.render().copy()]
                for j,cmd in enumerate(actions[i,:10],1):
                    env.step(cmd.astype(float))
                    if j in (5,10):
                        history.append(env.render().copy())
                histories.append(history)
                path=[env._data.joint("object_joint_0").qpos[:3].copy()]
                for j,cmd in enumerate(variant,1):
                    env.step(cmd.astype(float))
                    path.append(env._data.joint("object_joint_0").qpos[:3].copy())
                    if j in (1,5):
                        frames.append(env.render().copy())
                xyz.append(path)
            np.testing.assert_array_equal(histories[0],histories[1])
            xyz=np.array(xyz)
            np.testing.assert_allclose(xyz[0,0],xyz[1,0],atol=1e-9,rtol=0)
            z=encode(m,histories[0]+frames)
            history=z[:3][None].expand(2,-1,-1)
            block=np.concatenate((np.tile(actions[i,:10],(2,1,1)),u),axis=1)
            act=torch.tensor((block-mean)/sd,dtype=torch.float32).reshape(2,3,-1)
            forecast=m.predict(history,m.action_encoder(act))[:,-1]
            mid=z[[3,5]]; terminal=z[[4,6]]
            features.append(torch.cat((history[0,-1:],forecast,mid,terminal),0).numpy())
            labels=torch.stack((mid,terminal),dim=1)
            swapped=torch.stack((mid.flip(0),terminal),dim=1)
            loss=lambda y:(forecast-y[:,-1]).square().mean(1)
            torch.testing.assert_close(loss(labels),loss(swapped),rtol=0,atol=0)
            # If the goal must be reached at tick 1, how well does the exact tick-5
            # object position rank the two options? Average over both actual tick-1 goals.
            gap=np.linalg.norm(xyz[0]-xyz[1],axis=1)
            costs=np.linalg.norm(xyz[:,-1,None,:]-xyz[None,:,1,:],axis=-1)
            margin=costs[::-1].diagonal()-costs.diagonal()
            rank=np.where(abs(margin)<1e-9,.5,(margin>0).astype(float))
            rows.append(dict(episode=int(ids[i]),axis=int(axis),start_index=int(i),
                gap_mm=(1000*gap).tolist(),native_end_loss=loss(labels).tolist(),
                swapped_end_loss=loss(swapped).tolist(),swapped_tick1_latent_mse=float((mid[0]-mid[1]).square().mean()),
                oracle_terminal_goal_correct=rank.tolist(),xyz=xyz.tolist()))
    finally:
        env.close()
    (HERE/f"cube-prefix-swap-{begin}-{end}.json").write_text(json.dumps(rows,allow_nan=False))
    np.savez_compressed(HERE/f"cube-prefix-features-{begin}-{end}.npz", z=np.stack(features))
    print(begin,end,"done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("begin",type=int)
    p.add_argument("end",type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.begin,a.end)
