"""Exact numeric pose and action-window support in recorded expert trajectories."""
import hashlib
import json
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
f=np.load(D/'expert.npz')
s,a,o,l=[f[k] for k in ['state','action','ep_offset','ep_len']]
valid=np.concatenate([np.arange(j,j+n-25) for j,n in zip(o,l) if n>25])
poses=np.ascontiguousarray(s[valid,:5])
keys=poses.view(np.dtype('V20')).ravel()
_,back,count=np.unique(keys,return_inverse=True,return_counts=True)
repeated=valid[count[back]>1]
groups={}
for i in repeated:
    key=(s[i,:5].tobytes(),hashlib.blake2b(a[i:i+25],digest_size=16).digest())
    if key not in groups:
        groups[key]=[0,set(),set()]
    g=groups[key]
    g[0]+=1
    g[1].add(s[i,-2:].tobytes())
    g[2].add(s[i+25,:5].tobytes())
g=[v for v in groups.values() if v[0]>1]
out=dict(eligible_windows=len(valid),n_episodes=len(o),n_initial_poses=len(np.unique(s[o,:5],axis=0)),max_reset_agent_speed=float(np.max(np.linalg.norm(s[o,-2:],axis=1))),repeated_pose_windows=len(repeated),repeated_pose_action_groups=len(g),repeated_pose_action_windows=sum(v[0] for v in g),multi_velocity_groups=sum(len(v[1])>1 for v in g),multi_endpoint_pose_groups=sum(len(v[2])>1 for v in g),p75_agent_speed=float(np.quantile(np.linalg.norm(s[:,-2:],axis=1),.75)))
print(out)
(D/'official_support.json').write_text(json.dumps(out,indent=2))
