"""Distil one factual parameter write from a separate trajectory into ordinary two-step training."""
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from action_gradient_transfer import summarize as reduction
from action_moment import collect
from action_plane_summary import summarize as accuracy
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from repair_shared_write import score
from trace_offset import test_sets


def run(task):
    chunks=[panel(task,ROOT / x / task / "observations.npz") for x in ("prospective","timing","replication")]
    ids=np.concatenate([chunk[2] for chunk in chunks])
    z,u=[torch.cat([chunk[i] for chunk in chunks]) for i in (0,1)]
    tests=test_sets(task,set(ids))
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    w=head.weight.clone()
    a=model.action_encoder(u[:,:3])
    f=collect(model,z[:,:2],a[:,:2]).float()
    p=head(f)
    residual=z[:,2]-p
    direction=normalize(residual,dim=1)
    baseline=head(collect(model,torch.cat((z[:,:2],p[:,None]),1),a).float())
    records={tag:{} for tag in tests}
    details={}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        split=order.reshape(2,-1)
        # Cross-fit in both directions. A query cannot act as its own teacher.
        donors=torch.empty(len(ids),dtype=torch.long)
        wrong=donors.clone()
        for query,bank in (split,split.flip(0)):
            pick=(normalize(f[query],dim=1) @ normalize(f[bank],dim=1).T).argmax(1)
            donors[query]=bank[pick]
            wrong[query]=bank[(pick+1)%len(bank)]
        assert (ids!=ids[donors]).all()
        key=f[donors]/f[donors].square().sum(1,keepdim=True)
        length=.1*residual.norm(dim=1).median()
        def teacher(d, shared):
            middle=p+length*(f*key).sum(1,keepdim=True)*d
            reader=collect(model,torch.cat((z[:,:2],middle[:,None]),1),a).float()
            q=head(reader)
            if shared:
                q=q+length*(reader*key).sum(1,keepdim=True)*d
            return q-baseline
        targets={"neighbor_write":teacher(direction[donors],True),
                 "neighbor_middle_only":teacher(direction[donors],False),
                 "foreign_write":teacher(direction[wrong],True)}
        head.weight.requires_grad_(True)
        mid=head(f)
        predicted=model.predict(torch.cat((z[:,:2],mid[:,None]),1),a)[:,-1]
        ordinary,=torch.autograd.grad(.5*((mid-z[:,2]).square().sum()+(predicted-z[:,3]).square().sum()),
                                      head.weight,retain_graph=True)
        aux={mode:torch.autograd.grad(predicted,head.weight,displacement,retain_graph=True)[0]
             for mode,displacement in targets.items()}
        direct,=torch.autograd.grad(predicted,head.weight,z[:,3]-predicted.detach())
        head.weight.requires_grad_(False)
        aux["extra_terminal"]=direct
        steps={"two_step":-ordinary}
        for mode,g in aux.items():
            steps[mode]=-ordinary+ordinary.norm()*g/g.norm().clamp_min(1e-20)
        details[str(seed)]={"donor":ids[donors].tolist(),"cosine_with_terminal":{
            k:float(torch.nn.functional.cosine_similarity(g.flatten(),direct.flatten(),dim=0)) for k,g in aux.items()}}
        for mode,update in steps.items():
            head.weight.copy_(w+.003*w.norm()*update/update.norm())
            for tag,v in tests.items():
                records[tag].setdefault(mode,[]).append(score(model,v))
        head.weight.copy_(w)
    out={"ids":ids.tolist(),"held":{k:v[0] for k,v in tests.items()},"seeds":details,"panels":{}}
    for tag,s in records.items():
        acc={k:[v[1] for v in r] for k,r in s.items()}
        mse={k:torch.stack([v[0] for v in r]).mean(0) for k,r in s.items()}
        out["panels"][tag]={k:{"physical":accuracy(acc,k)["neighbor_write"],
                           "mse":reduction(mse[k]-mse["neighbor_write"],mse[k])}
                           for k in s if k!="neighbor_write"}
    (HERE/f"neighbor-write-step-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["panels"]["natural"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task_name in sys.argv[1:]:
        run(task_name)
