"""Freeze predictions for a single-execution choice among keep or search, starting from either arm."""
import numpy as np
import torch

from action_bounds import dump,hash_file
from alias_start import OUT,load
from prospective import model_for
from search_value_trial import components
from time_warning import TASKS
from time_warning_report import load_runs


def design(h,g,cost,radial):
    image=np.square(h-g).sum(-1)
    return np.log1p(np.stack([np.broadcast_to(image[:,None],cost.shape),cost,radial],axis=-1))


def fit_predict():
    torch.set_num_threads(1)
    archive=load_runs()
    training,stats={},{}
    for task in TASKS:
        rows=[r for r in archive if r["task"]==task]
        with np.load(OUT/("repeat-"+task)/"input.npz") as z:
            p=dict(z)
        plans=np.load(OUT/("time-"+task)/"actions.npy")
        center=np.array(load(OUT/"value-fit.json")[task]["center"])
        model=model_for(task,plans.shape[-1])
        components_,cost=components(model,p,plans,p["start"],p["goal"],center)
        x=design(p["start"],p["goal"],cost,components_[:,:,0])[:,1]
        y=np.array([[r["before"][1],r["full"][1]] for r in rows])>0
        mean,sd,ybar=x.mean(0),x.std(0).clip(1e-8),y.mean(0)
        training[task]=((x-mean)/sd,y-ybar)
        stats[task]=(mean,sd,ybar)
    x=np.concatenate([a for a,b in training.values()])
    y=np.concatenate([b for a,b in training.values()])
    coef=np.linalg.solve(x.T@x / len(y) + .1*np.eye(3),x.T@y/len(y))
    for task in TASKS:
        folder=OUT/("value-"+task)
        rows=load(folder/"forecast.json")
        qs=[r["q"] for r in rows]
        with np.load(OUT.parent/"timing"/task/"observations.npz") as p:
            c=np.array([r["cost"] for r in rows])
            radial=np.array([r["components"] for r in rows])[:,:,0]
            features=design(p["start"][qs],p["goal"][qs],c,radial)
        mean,sd,ybar=stats[task]
        probs=np.clip((features-mean)/sd@coef+ybar,0,1)
        # columns: select a source for direct execution and for complete search separately
        best=probs.max(axis=1)
        result=dict(prior_search=bool(ybar[1]>ybar[0]),train_rates=ybar.tolist(),
                    outcomes=[dict(episode=r["episode"],p=pi.tolist(),search=bool(b[1]>b[0]))
                              for r,pi,b in zip(rows,probs,best,strict=True)])
        dest=folder/"optional-forecast.json"
        assert not dest.exists()
        dump(dest,result)
        dest.with_suffix(".sha256").write_text(hash_file(dest))


if __name__=="__main__":
    fit_predict()
