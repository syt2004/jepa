"""Matched direction control using strictly pre-search inputs."""
import hashlib
import json
import sys

import numpy as np
import torch

from conditional_support import distance, scale
from mean_edit import FOLDER,cases,model_for,OUT,load
from unscreened_distillation import gather
from loss import forecast


@torch.inference_mode()
def score(task):
    torch.set_num_threads(1)
    folder,pack,pairs,actions=cases(task,FOLDER)
    q=[r["q"] for r in pairs]
    archive=gather(task,load(OUT/f"teacher-{task}.json"))
    edits=archive["cem"]-archive["actions"]
    metric=0.
    for key,source in (("start","h"),("goal","g")):
        bank=archive[source].reshape(len(edits),-1)
        metric+=distance(pack[key][q].reshape(len(q),-1),bank)/scale(bank)
    near=np.argsort(metric,kind="stable",axis=1)[:,:8]
    fixed=edits[np.random.default_rng(47119).choice(len(edits),8,replace=False)].mean(0)
    model=model_for(task,len(pack["sd"]))
    norm=lambda v:np.linalg.norm(v/pack["sd"])
    fixed_norm=float(norm(fixed))
    assert fixed_norm>0
    rows=[]
    for i,r in enumerate(pairs):
        local=edits[near[i]].mean(0)
        matched=fixed*(norm(local)/fixed_norm)
        np.testing.assert_allclose(norm(matched),norm(local),rtol=1e-8)
        row=dict(q=r["q"],episode=r["episode"])
        direction=[local,fixed,matched]
        for name,delta in zip(("mean","fixed_mean","fixed_length_matched"),direction,strict=True):
            u=torch.tensor((actions[i]+delta-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(2,5,-1)
            h=torch.from_numpy(pack["start"][q[i]]).reshape(1,1,-1).expand(2,1,-1)
            g=torch.from_numpy(pack["goal"][q[i]]).reshape(1,-1)
            cost=(forecast(model,h,u)-g).square().sum(-1)
            row[name]=float(cost[1]-cost[0])
        rows.append(row)
    for i,(a,b) in enumerate(zip(load(folder/"a"/"scores.json"),load(folder/"b"/"scores.json"),strict=True)):
        np.testing.assert_allclose(rows[i]["mean"],b["mean"]-a["mean"],rtol=1e-6,atol=1e-6)
    output=folder/"direction-scores.json"
    blob=json.dumps(rows,indent=2,allow_nan=False).encode()
    if output.exists():
        assert output.read_bytes()==blob
    else:
        assert not list(folder.glob("physical-*.json"))
        output.write_bytes(blob)
        output.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest())
    print(task,len(rows),"controls match frozen primary",flush=True)


if __name__=="__main__":
    score(sys.argv[1])
