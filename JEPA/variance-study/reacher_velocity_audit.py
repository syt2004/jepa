"""Held-out native Reacher data: how much velocity information is lost by resetting history?"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
d=np.load(ROOT/"native/reacher_prefix.npz")
rng=np.random.default_rng(20261121)
order=rng.permutation(d["ep_offset"].size)
ref_ids, test_ids=order[:192],order[192:]
angles=d["qpos"]
velocity=d["qvel"]
# Sine/cosine distance respects periodic joint coordinates. Use privileged angles
# for this support audit, never as an input to the visual world model.
poses=np.concatenate((np.sin(angles),np.cos(angles)),axis=1)
refs=np.flatnonzero(np.isin(d["ep_idx"],ref_ids)&(d["step_idx"]>=10)&(d["step_idx"]<=175))
test=d["ep_offset"][test_ids]+rng.integers(10,176,size=len(test_ids))
records=[]
for history in (1,3):
    def features(index):
        return np.concatenate([poses[index-5*j] for j in range(history)],axis=1)
    tree=cKDTree(features(refs))
    dist,nearest=tree.query(features(test),k=512)
    for index,ds,neighbors in zip(test,dist,nearest):
        selected=[]
        episodes=set()
        for item in refs[neighbors]:
            ep=int(d["ep_idx"][item])
            if ep not in episodes:
                selected.append(item)
                episodes.add(ep)
            if len(selected)==4:
                break
        assert len(selected)==4
        v=velocity[selected]
        err=velocity[index]-v.mean(axis=0)
        records.append(dict(history=history,episode=int(d["ep_idx"][index]),
                            step=int(d["step_idx"][index]),sqerr=float(err@err),
                            donor_dispersion=float(((v-v.mean(0))**2).sum(1).mean()),
                            pose_gap=float(np.linalg.norm(poses[selected]-poses[index],axis=1).mean())))
with (ROOT/"native/reacher_velocity_queries.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=records[0])
    writer.writeheader();writer.writerows(records)
report={}
for h in (1,3):
    data=[r for r in records if r["history"]==h]
    report[str(h)]=dict(queries=len(data),donor_episodes=len(ref_ids),
                       velocity_vector_rmse=float(np.sqrt(np.mean([r["sqerr"] for r in data]))),
                       mean_donor_dispersion=float(np.mean([r["donor_dispersion"] for r in data])),
                       median_pose_gap=float(np.median([r["pose_gap"] for r in data])))
print(json.dumps(report,indent=2))
(ROOT/"native/reacher_velocity_audit.json").write_text(json.dumps(report,indent=2))
