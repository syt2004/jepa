"""Compare replay images to released pixels at matching recorded poses and indices."""
import json
import numpy as np
from PIL import Image
from method_pilot import HERE,ROOT
from data import read
from physics import environment


def run():
    with np.load(HERE/"fresh-reacher.npz") as f:
        eps,idx=f["eps"],f["idx"]
        controls=f["actions"]
    blocked=set(eps)
    for split in ("prospective","timing","replication"):
        with np.load(ROOT/split/"reacher/observations.npz") as f:
            blocked.update(f["eps"])
    train=np.random.default_rng(473101).choice(np.setdiff1d(np.arange(256),list(blocked)),24,replace=False)
    selected=np.r_[eps,train]
    raw,u,_,_,groups,at,states=read("reacher",episode_selector=lambda _:selected,episode_limit=384,
            recorded_indices=dict(zip(eps.tolist(),idx.tolist())),anchor_frames=True)
    np.testing.assert_array_equal(at[:len(eps)],idx)
    np.testing.assert_array_equal(groups,selected)
    np.testing.assert_array_equal(u[:len(eps)],controls)
    env,_=environment("reacher")
    output=[]
    try:
        for i in range(len(groups)):
            env.reset(seed=911+i)
            env.env.task.target_qpos=None
            frames=[]
            for j in range(6):
                index=2*len(groups)+6*i+j
                env.set_state(states["qpos"][index].copy(),states["qvel"][index].copy())
                frames.append(env.render().copy())
            output.append(frames)
    finally:
        env.close()
    sim=np.array(output)
    pairs=np.concatenate([np.concatenate([raw[i,j],sim[i,j],np.minimum(255,4*np.abs(raw[i,j].astype(int)-sim[i,j])).astype(np.uint8)],1)
                          for i,j in ((0,0),(1,1),(2,2))])
    Image.fromarray(pairs).save(HERE/"reacher-render-pairs.png")
    delta=raw.astype(np.int16)-sim
    # A single additive field fitted only on other episodes. Median excludes moving foreground.
    correction=np.rint(np.median(delta[len(eps):].reshape(-1,*raw.shape[2:]),axis=0)).astype(np.int16)
    np.savez_compressed(HERE/"reacher-appearance-field.npz",fit=train,offset=correction)
    delta=delta[:len(eps)]
    aligned=np.clip(sim[:len(eps)].astype(np.int16)+correction,0,255).astype(np.uint8)
    info={"ids":eps.tolist(),"mae":np.abs(delta).mean((1,2,3,4)).tolist(),
          "corrected_mae":np.abs(aligned.astype(np.int16)-raw[:len(eps)]).mean((1,2,3,4)).tolist(),
          "fit":train.tolist(),"channel_bias":delta.mean((0,1,2,3)).tolist(),"rgb_equal":np.all(delta==0,axis=-1).mean((1,2,3)).tolist()}
    (HERE/"reacher-render-pairs.json").write_text(json.dumps(info,allow_nan=False))


if __name__=="__main__":
    run()
