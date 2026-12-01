"""Test the nested-history moment of the original one-step JEPA objective, without updating LeWM."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "witness-study"
sys.path.insert(0, str(ROOT))
from prospective import model_for


@torch.inference_mode()
def read_panel(task, split, model):
    with np.load(ROOT / split / task / "observations.npz") as z:
        e = torch.from_numpy(z["anchors"])
        controls = (z["actions"] - z["mean"]) / z["sd"]
        episodes = z["eps"].copy()
    u = torch.tensor(controls, dtype=torch.float32).reshape(len(e), 5, -1)
    act = model.action_encoder(u)
    windows = []
    for j in (2, 3, 4):
        short = model.predict(e[:, j:j+1], act[:, j:j+1])[:, -1]
        long = model.predict(e[:, j-2:j+1], act[:, j-2:j+1])[:, -1]
        copied = model.predict(e[:, j:j+1].expand(-1,3,-1), act[:, j:j+1].expand(-1,3,-1))[:, -1]
        # With a single token, attention cannot use older states. Change only its position embedding.
        predictor = model.predictor
        last_slot = model.pred_proj(predictor.transformer(e[:,j:j+1] + predictor.pos_embedding[:,2:3],
                                                          act[:,j:j+1])[:,0])
        same_slot = model.pred_proj(predictor.transformer(e[:,j:j+1] + predictor.pos_embedding[:,:1],
                                                          act[:,j:j+1])[:,0])
        torch.testing.assert_close(short, same_slot, atol=2e-5, rtol=1e-5)
        windows.append(torch.stack([e[:,j], e[:,j+1], short, long, copied, last_slot],dim=1).double().numpy())
    return episodes, np.stack(windows, axis=1), u[:,2:].numpy()


def ridge(train, target, test):
    # A diagnostic witness predicts only differences between frozen model outputs.
    # Its fitting labels never contain the next frame or any physical outcomes.
    x = train.reshape(-1,train.shape[-1])
    y = target.reshape(-1,target.shape[-1])
    xc, yc = x-x.mean(0), y-y.mean(0)
    gram = xc @ xc.T
    scale = np.trace(gram)/len(gram)
    alpha = np.linalg.solve(gram + .1*scale*np.eye(len(gram)), yc)
    return (test-x.mean(0)) @ xc.T @ alpha + y.mean(0)


def terms(x):
    now, target, short, long, copy, slot = np.moveaxis(x,2,0)
    return now, target, short, long-short, copy-short, slot-short


def metrics(panel, probe, control, ids):
    now, target, short, delta, copy, slot = terms(panel)
    residual = target-short
    dot = lambda a,b: (a*b).sum(-1).mean(1)
    short_loss = dot(residual,residual)
    d2 = dot(delta,delta)
    values = {"short":short_loss,"revision":d2,"long_gain":2*dot(residual,delta)-d2,
              "witness":2*dot(delta,probe)-dot(probe,probe),"placebo":2*dot(delta,control)-dot(control,control),
              "short_projection":dot(residual,probe),"long_projection":dot(residual-delta,probe),
              "copy_gain":2*dot(residual,copy)-dot(copy,copy),"slot_gain":2*dot(residual,slot)-dot(slot,slot)}
    groups,index=np.unique(ids,return_inverse=True)
    rng=np.random.default_rng(45841)
    w=np.vstack([np.ones(len(groups)),rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=4000)])[:,index]
    def ratio(a,b):
        val=(w@values[a])/(w@values[b])
        return [float(val[0]),*np.quantile(val[1:],[.025,.975]).tolist()]
    return dict(episodes=len(panel),groups=len(groups),transitions=3*len(panel),short_mse=short_loss.mean()/panel.shape[-1],
                long_gain=ratio("long_gain","short"),predictable_revision=ratio("witness","revision"),
                shuffled_history_control=ratio("placebo","revision"),short_projection=ratio("short_projection","short"),
                long_projection=ratio("long_projection","short"),copy_gain=ratio("copy_gain","short"),
                slot_gain=ratio("slot_gain","short"),revision_over_short=ratio("revision","short"))


def run(task):
    torch.set_num_threads(1)
    with np.load(ROOT/"timing"/task/"observations.npz") as z:
        model=model_for(task,len(z["sd"])).requires_grad_(False)
    train_ids,train,_=read_panel(task,"prospective",model)
    def features(p):
        now,_,short,_,_,_=terms(p)
        return np.concatenate([now,short-now],axis=-1)
    revision=terms(train)[3]
    placebo=revision[np.random.default_rng(811707).permutation(len(train))]
    results={}
    panels,ids=[],[]
    group=lambda a: a//101 if task=="pusht" else a
    for split in ("timing","replication"):
        test_ids,test,_=read_panel(task,split,model)
        mask=~np.isin(group(test_ids),group(train_ids))
        panels.append(test[mask])
        ids.append(group(test_ids[mask]))
    assert not set(ids[0]) & set(ids[1])
    for label,x,g in zip(("first","second","all"),[*panels,np.concatenate(panels)],[*ids,np.concatenate(ids)]):
        feat=features(x)
        probe=ridge(features(train),revision,feat)
        control=ridge(features(train),placebo,feat)
        results[label]=metrics(x,probe,control,g)
    (HERE/f"history-{task}.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(task,results["all"],flush=True)


if __name__=="__main__":
    for task in sys.argv[1:]:
        run(task)
