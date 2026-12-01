"""Compare physical and decoded action fragility on identical, external edits."""
import json
import sys

import numpy as np
import torch

from paired_training import OUT,ROOT,SPLITS,read
from progress_replay import replay
from physics import environment
from task_units import FIELD,error_units,load,model_for,native,readout
from loss import forecast


def get_bank(source,ref):
    edits=np.load(ref/"cem-actions.npy")-source["actions"]
    norms=np.sqrt(((edits/source["sd"])**2).mean(axis=(1,2)))
    selected=np.random.default_rng(982613).choice(len(edits),8,replace=False)
    bank=edits[selected]*(np.median(norms)/norms[selected])[:,None,None]
    return np.concatenate((bank,-bank))


def task_inputs(folder,split):
    if split=="probability":
        with np.load(folder/"test.npz") as archive:
            return dict(archive)
    pack=load(folder)
    if split in ("timing","replication"):
        n=len(pack["eps"])
        field=FIELD[folder.name]
        raw=pack[field]
        pack[field]=raw[:2*n].copy()
        pack[field][1::2]=raw[2*n+4:8*n:6]
    return pack


def failed(task,env,point,goal):
    if task=="pusht":
        return not bool(env.eval_state(goal,point)[0])
    err=error_units(task,point,goal)
    return bool(err>1 if task=="cube" else err>=1)


@torch.inference_mode()
def run(task):
    torch.set_num_threads(1)
    ref=ROOT/"prospective"/task
    source=load(ref)
    bank=get_bank(source,ref)
    model=model_for(task,len(source["sd"]))
    decode=readout(task,[ref])
    env,push=environment(task)
    all_pairs=read(OUT/"inputs.json")
    rows=[]
    for split in SPLITS:
        folder=ROOT/split/task
        pack=task_inputs(folder,split)
        names={"timing":("placement-early","placement-late"),"replication":("placement-early","placement-late"),
               "probability":("original","alternative"),"factual-support":("original","reversed")}[split]
        selected=[r for r in all_pairs if r["task"]==task and r["split"]==split]
        halves=[]
        for name in names:
            view=load(folder/name)
            mapping={r["q"]:i for i,r in enumerate(read(folder/name/"scores.json"))}
            records=[]
            for row in selected:
                q=row["q"]
                j=mapping[q]
                assert row["episode"]==pack["eps"][q]==view["eps"][j]
                a=view["actions"][j]
                g=native(task,pack[FIELD[task]][2*q+1])
                variants=np.concatenate([a[None],a[None]+bank])
                pts=np.stack([replay(task,env,push,pack,q,v) for v in variants])
                assert not failed(task,env,pts[0],g)
                u=torch.tensor((variants-source["mean"])/source["sd"],dtype=torch.float32).reshape(len(variants),5,-1)
                h=torch.from_numpy(view["start"][j]).expand(len(variants),1,-1)
                expected=decode(forecast(model,h,u).numpy())
                expected_goal=decode(view["goal"][j:j+1])[0]
                rel=error_units(task,expected[1:],expected[0],local=True)
                absolute=error_units(task,expected[1:],expected_goal,local=True)
                test=lambda z: z>1 if task=="cube" else z>=1
                prob=lambda events: float((np.count_nonzero(events)+.5)/(len(events)+1))
                records.append(dict(initial_error=float(error_units(task,pts[0],g)),
                        physical=prob([failed(task,env,v,g) for v in pts[1:]]),
                        physical_centered=prob([failed(task,env,v,pts[0]) for v in pts[1:]]),
                        decoded=prob(test(absolute)),decoded_centered=prob(test(rel))))
            halves.append(records)
        for row,a,b in zip(selected,*halves,strict=True):
            rows.append(dict(**row,arm_a=a,arm_b=b))
        print(task,split,len(selected),flush=True)
    (OUT/f"fragility-{task}.json").write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=="__main__":
    run(sys.argv[1])
