"""Learn the scale of a local CEM approximation and test it on matched successful starts."""
import hashlib
import json
import sys

import numpy as np
import torch

from paired_fragility import task_inputs
from paired_training import OUT,ROOT,SPLITS,read
from progress_replay import replay
from physics import environment
from task_units import FIELD,error_units,load,model_for,native,readout
from loss import forecast


def direction(model,start,goal,controls):
    size=controls.numel()
    basis=torch.eye(size).reshape(size,*controls.shape)
    actions=torch.cat([controls[None],controls+.02*basis,controls-.02*basis])
    h=torch.from_numpy(start).expand(len(actions),1,-1)
    z=forecast(model,h,actions).double()
    j=(z[1:size+1]-z[size+1:]).T/.04
    gram=j.T@j
    lam=gram.diag().mean().clamp_min(1e-10)
    residual=z[0]-torch.from_numpy(goal).reshape(-1)
    step=-torch.linalg.solve(gram+lam*torch.eye(size),j.T@residual)
    assert float((j.T@residual)@step)<=1e-8
    return step.reshape_as(controls).numpy()


def source_inputs(task):
    src=ROOT/"prospective"/task
    ref=load(src)
    return src,ref,model_for(task,ref["actions"].shape[-1])


def ctrl(a,ref):
    return torch.tensor((a-ref["mean"])/ref["sd"],dtype=torch.float32).reshape(5,-1)


def names_for(split):
    if split in ("timing","replication"):
        return ("placement-early","placement-late")
    return ("original","reversed" if split=="factual-support" else "alternative")


@torch.inference_mode()
def freeze(task):
    torch.set_num_threads(1)
    src,ref,m=source_inputs(task)
    target=(np.load(src/"cem-actions.npy")-ref["actions"])/ref["sd"]
    u=np.array([direction(m,h,g,ctrl(a,ref)).reshape(a.shape) for a,h,g in
                zip(ref["actions"],ref["start"],ref["goal"],strict=True)])
    alpha=max(0.,float((u*target).sum()/np.square(u).sum()))
    decode=readout(task,[src])
    rows=read(OUT/"inputs.json")
    results=[]
    for split in SPLITS:
        root=ROOT/split/task
        qs=[r for r in rows if r["task"]==task and r["split"]==split]
        for side,name in enumerate(names_for(split)):
            folder=root/name
            obs=load(folder)
            mapping={r["q"]:i for i,r in enumerate(read(folder/"scores.json"))}
            for row in qs:
                q=row["q"]
                j=mapping[q]
                a,h,g=obs["actions"][j],obs["start"][j],obs["goal"][j]
                assert obs["eps"][j]==row["episode"]
                controls=ctrl(a,ref)
                edit=alpha*direction(m,h,g,controls)
                d=torch.tensor(edit,dtype=controls.dtype)
                plans=torch.stack([controls,controls+d,controls-d])
                predicted=forecast(m,torch.from_numpy(h).expand(3,1,-1),plans).numpy()
                z=decode(predicted)
                dist=error_units(task,z[1:],z[0],local=True)
                results.append(dict(q=q,j=j,episode=row["episode"],split=split,arm=side,alpha=alpha,
                                    edit=edit.reshape(a.shape).tolist(),model_distance=dist.tolist()))
    blob=json.dumps(results,separators=(",",":"),allow_nan=False).encode()
    dest=OUT/f"direction-{task}.json"
    dest.write_bytes(blob)
    dest.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest())
    print(task,len(results),alpha,"frozen",flush=True)


def actual_edits(folder,split,name,q,j,initial,sd):
    if split in ("timing","replication"):
        file="unshifted-actions.npy" if split=="replication" and name=="placement-late" else "cem-actions.npy"
        plans=[np.load(folder/name/file,mmap_mode="r")[j]]
    elif split=="probability":
        plans=[np.load(folder/name/f"seed-{seed}-actions.npy",mmap_mode="r")[j] for seed in (713413,824953)]
    else:
        own=folder/name
        second=np.load(folder/"cem-actions.npy",mmap_mode="r")[q] if name=="original" else np.load(own/"seed-181964-actions.npy",mmap_mode="r")[j]
        plans=[np.load(own/"cem-actions.npy",mmap_mode="r")[j],second,np.load(own/"seed-742191-actions.npy",mmap_mode="r")[j]]
    return (np.array(plans)-initial)/sd


def evaluate(task):
    file=OUT/f"direction-{task}.json"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==file.with_suffix(".sha256").read_text()
    records=read(file)
    env,push=environment(task)
    summary=[]
    for split in SPLITS:
        folder=ROOT/split/task
        pack=task_inputs(folder,split)
        for side,name in enumerate(names_for(split)):
            obs=load(folder/name)
            for r in records:
                if (r["split"],r["arm"])!=(split,side):
                    continue
                q,j=r["q"],r["j"]
                a=obs["actions"][j]
                edit=np.array(r["edit"])
                actual=actual_edits(folder,split,name,q,j,a,pack["sd"])
                energy=np.square(actual).mean(axis=(1,2))
                energy_hat=float(np.square(edit).mean())
                cos=(actual*edit).mean(axis=(1,2))/np.maximum(np.sqrt(energy*energy_hat),1e-12)
                err=np.square(actual-edit).mean(axis=(1,2))
                g=native(task,pack[FIELD[task]][2*q+1])
                p=[replay(task,env,push,pack,q,a+sign*edit*pack["sd"]) for sign in (1,-1)]
                distances=[float(error_units(task,z,g)) for z in p]
                summary.append(dict(split=split,q=q,episode=r["episode"],arm=side,model=r["model_distance"],
                                    physical=distances,cos=cos.tolist(),squared_error=err.tolist(),
                                    squared_actual=energy.tolist(),squared_prediction=energy_hat))
    (OUT/f"edit-replay-{task}.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(task,len(summary),"evaluated",flush=True)


if __name__=="__main__":
    {"freeze":freeze,"evaluate":evaluate}[sys.argv[1]](sys.argv[2])
