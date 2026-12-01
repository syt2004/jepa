"""Does a later achieved goal identify the task ruler after accounting for hindsight selection?"""
import json
import sys
import numpy as np

from action_frame_coordinates import run as replay
from method_pilot import HERE
from task_units import error_units


def metrics(task,src,goals):
    delta=src[:,:,None]-goals[:,None]
    if task=="pusht":
        a=np.linalg.norm(delta[...,:2],axis=-1)/20
        angle=np.abs(np.arctan2(np.sin(delta[...,4]),np.cos(delta[...,4])))/(np.pi/9)
        b=np.maximum(np.linalg.norm(delta[...,2:4],axis=-1)/20,angle)
    elif task=="reacher":
        v=np.abs(np.arctan2(np.sin(delta),np.cos(delta)))/.05
        a,b=v[...,0],v[...,1]
    elif task=="cube":
        a=np.linalg.norm(delta[...,:2],axis=-1)/.04
        b=np.abs(delta[...,2])/.04
    else:
        a,b=np.abs(delta[...,0])/16,np.abs(delta[...,1])/16
    return {"task":error_units(task,src[:,:,None],goals[:,None],local=True),
            "first":np.hypot(2*a,b),"second":np.hypot(a,2*b)}


def compare(c,first,second,margin):
    k=c[first].shape[1]
    def gaps(x):
        return x-x.diagonal(axis1=1,axis2=2)[:,None]
    a,b=gaps(c[first]),gaps(c[second])
    eligible=(np.abs(a)>margin)&(np.abs(b)>margin)
    conflict=eligible&(a*b<0)
    win=(a>0)&conflict
    n=len(a)
    def per(mask,cols):
        return mask[:,:,cols].sum((1,2))
    # Factual selected command versus eight competitors. Each alternative pseudo-demonstration
    # competes with the seven OTHER invented commands: never use the factual action as its rival.
    alt=conflict.copy();alt[:,0,:]=False
    altwin=win.copy();altwin[:,0,:]=False
    totals=np.stack([per(win,[0]),per(conflict,[0]),per(altwin,np.arange(1,k)),per(alt,np.arange(1,k))],1)
    def rate(x,y):
        return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)
    orig=totals.sum(0)
    w=np.random.default_rng(96231).multinomial(n,np.full(n,1/n),5000)
    b0,b1,b2,b3=(w@totals).T
    delta=100*(rate(b0,b1)-rate(b2,b3))
    ci=np.nanquantile(delta,[.025,.975]) if np.isfinite(delta).any() else [None,None]
    return {"logged_first_wins":int(orig[0]),"logged_conflicts":int(orig[1]),
            "pseudo_first_wins":int(orig[2]),"pseudo_conflicts":int(orig[3]),
            "logged_starts":int((totals[:,1]>0).sum()),"pseudo_starts":int((totals[:,3]>0).sum()),
            "advantage_interval_pp":[None if x is None else float(x) for x in ci]}


def run(task):
    ids,s,y=replay(task,return_continuation=True)
    # Cache the tiny coordinate table for verification; no rendered frames are saved.
    out={"ids":ids,"current":s.tolist(),"future":y.tolist(),"results":{}}
    for goal_name,g in (("own_future",y),("unrelated_future",np.roll(y,1,axis=0))):
        costs=metrics(task,s,g)
        out["results"][goal_name]={}
        for margin in (.01,.1,.25):
            out["results"][goal_name][str(margin)]={l+"_"+r:compare(costs,l,r,margin)
                for l,r in (("task","second"),("task","first"),("first","second"))}
    (HERE/f"hindsight-ruler-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["results"]["own_future"]["0.1"]["task_second"],flush=True)


if __name__=="__main__":
    run(sys.argv[1])
