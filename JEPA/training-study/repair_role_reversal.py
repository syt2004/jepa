"""Exactly realize the same single-trajectory middle repair in state space and shared weights."""
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from action_moment import collect
from method_pilot import HERE, ROOT, model_for, panel


@torch.no_grad()
def run(task):
    train = [panel(task, ROOT / split / task / "observations.npz")
             for split in ("prospective", "timing", "replication")]
    source_ids = np.concatenate([part[2] for part in train])
    source, raw = [torch.cat([part[i] for part in train]) for i in (0,1)]
    test, commands, held_ids = panel(task,HERE / f"fresh-{task}.npz")
    assert set(source_ids).isdisjoint(held_ids) and len(set(held_ids))==len(held_ids)
    model = model_for(task, raw.shape[-1]//5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    ref = model.predict(source[:,:2],model.action_encoder(raw[:,:2]))[:,-1]
    radius = (source[:,2]-ref).norm(dim=1).median()
    result = {"training_ids":source_ids.tolist(),"held":held_ids.tolist(),"radii":{}}
    u = model.action_encoder(commands[:,:3])
    f = collect(model,test[:,:2],u[:,:2]).float()
    p = head(f)
    d = normalize(test[:,2]-p,dim=1)
    def reader(middle):
        return collect(model,torch.cat((test[:,:2],middle[:,None]),1),u).float()
    initial = (head(reader(p))-test[:,3]).double().square().mean(1)
    for fraction in (.01,.1):
        length = fraction * radius
        next_feature = reader(p + length*d)
        fixed = head(next_feature)
        shared = fixed + (length * (next_feature*f).sum(1) / f.square().sum(1))[:,None]*d
        # Verify actual parameter writes on independent examples, including both recurrent invocations.
        backup = head.weight.clone()
        for ix in range(min(4,len(test))):
            head.weight.copy_(backup + length * torch.outer(d[ix],f[ix]) / f[ix].square().sum())
            via_w = model.predict(test[ix:ix+1,:2],u[ix:ix+1,:2])[:,-1]
            q = model.predict(torch.cat((test[ix:ix+1,:2],via_w[:,None]),1),u[ix:ix+1])[:,-1]
            torch.testing.assert_close(via_w[0],p[ix]+length*d[ix],rtol=3e-5,atol=1e-5)
            torch.testing.assert_close(q[0],shared[ix],rtol=3e-5,atol=1e-5)
            head.weight.copy_(backup)
        private_gain = initial - (fixed-test[:,3]).double().square().mean(1)
        shared_gain = initial - (shared-test[:,3]).double().square().mean(1)
        positive = private_gain>0
        harmed = shared_gain<0
        result["radii"][str(fraction)] = {"per_log":[private_gain.tolist(),shared_gain.tolist()],
            "private_helps":int(positive.sum()),"shared_helps":int((~harmed & (shared_gain!=0)).sum()),
            "private_helps_shared_hurts":int((positive & harmed).sum()),
            "private_hurts_shared_helps":int(((private_gain<0) & (shared_gain>0)).sum()),
            "private_gain_pct":float(100*private_gain.sum()/initial.sum()),
            "shared_gain_pct":float(100*shared_gain.sum()/initial.sum())}
    # Write each of the disjoint training examples separately, and apply it to all 48 held logs.
    source_f = collect(model,source[:,:2],model.action_encoder(raw[:,:2])).float()
    source_d = normalize(source[:,2]-head(source_f),dim=1)
    key = source_f / source_f.square().sum(1,keepdim=True)
    length = .1 * radius
    per_writer = []
    for writer in range(len(source)):
        displacement = length * (f @ key[writer])[:,None] * source_d[writer]
        read_f = reader(p+displacement)
        q = head(read_f) + length * (read_f @ key[writer])[:,None]*source_d[writer]
        per_writer.append(initial - (q-test[:,3]).double().square().mean(1))
    gains = torch.stack(per_writer)
    ix = torch.arange(len(held_ids))
    near = (normalize(source_f,dim=1) @ normalize(f,dim=1).T).argmax(0)
    oracle_direction = (source_d @ d.T).argmax(0)
    chosen_key = key[near]
    def with_chosen_key(dir_per_query):
        delta_p = length * (f*chosen_key).sum(1,keepdim=True) * dir_per_query
        read_f = reader(p+delta_p)
        forecast = head(read_f) + length*(read_f*chosen_key).sum(1,keepdim=True)*dir_per_query
        return initial - (forecast-test[:,3]).double().square().mean(1)
    torch.testing.assert_close(with_chosen_key(source_d[near]),gains[near,ix],rtol=.001,atol=1e-6)
    controls = torch.stack([with_chosen_key(source_d[(near+j)%len(source)])
                            for j in range(1,len(source))]).mean(0)
    matched = with_chosen_key(source_d[near])
    from action_gradient_transfer import summarize
    result["disjoint_transfer"] = {
        "all_mean":float(100*gains.mean(0).sum()/initial.sum()),
        "nearest_by_history":float(100*gains[near,ix].sum()/initial.sum()),
        "matched_key_unrelated_direction":float(100*controls.sum()/initial.sum()),
        "direction_advantage":summarize(matched-controls,initial),
        "nearest_by_revealed_error_direction":float(100*gains[oracle_direction,ix].sum()/initial.sum()),
        "positive_pairs":int((gains>0).sum()),"pairs":gains.numel(),
        "positive_per_held":(gains>0).sum(0).tolist()}
    (HERE/f"repair-role-reversal-{task}.json").write_text(json.dumps(result,allow_nan=False))
    tag=result["radii"]["0.1"]
    print(task,len(test),{k:v for k,v in tag.items() if k!="per_log"},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task_name in sys.argv[1:]:
        run(task_name)
