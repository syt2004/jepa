"""Can original logged sequences identify fixed-horizon choices at identical physical starts?"""
import json
import numpy as np
from cube_expert_audit import HERE,load_fields


def run():
    states=[];actions=[];indices=[];positions=[]
    for begin in (0,512):
        starts,lengths,d=load_fields(begin,begin+512,["qpos","qvel","action"])
        assert np.all(lengths==201)
        ix=(starts[:,None]-starts[0]+np.arange(176)).ravel()
        states.append(np.concatenate((d["qpos"][ix],d["qvel"][ix]),axis=1))
        indices.append(ix+starts[0])
        actions.append(d["action"])
        positions.append(d["qpos"][:,-7:-4])
    st=np.ascontiguousarray(np.concatenate(states))
    assert np.isfinite(st).all()
    st[st==0]=0. # canonicalize signed floating point zero
    keys=st.view(np.dtype((np.void,st.shape[1]*st.dtype.itemsize))).ravel()
    _,inverse,counts=np.unique(keys,return_inverse=True,return_counts=True)
    order=np.argsort(inverse)
    boundaries=np.r_[0,np.cumsum(counts)]
    logrows=np.concatenate(indices)
    a=np.concatenate(actions)
    xyz=np.concatenate(positions)
    distinct_actions=0; separated=0
    for g in np.flatnonzero(counts>1):
        idx=logrows[order[boundaries[g]:boundaries[g+1]]]
        u=a[idx[:,None]+np.arange(25)]
        if np.any(u!=u[0]):
            distinct_actions+=1
            pos=xyz[idx+25]
            separated+=int(any(np.any(np.linalg.norm(pos-v,axis=1)>.04) for v in pos))
    out=dict(episodes=1024,eligible_starts=len(st),distinct_physical_starts=len(counts),
        repeated_start_groups=int((counts>1).sum()),multiple_logged_sequences=distinct_actions,
        multiple_sequences_with_outcomes_over_40mm=separated,fields=["qpos","qvel"])
    (HERE/"cube-expert-support.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    run()
