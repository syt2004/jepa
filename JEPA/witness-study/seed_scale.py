"""Separate finite-radius dynamics from the curvature of LeWM's squared goal distance."""
import sys
from itertools import islice

import numpy as np
import torch

from alias_start import OUT, dump, load
from loss import forecast
from path_margin_report import describe, weights
from seed_risk import archive, gradients
from time_warning import TASKS
from prospective import model_for


RADII = (.003,.1,1.)


@torch.inference_mode()
def compare(model,h,g,center,a,seed):
    noise=torch.randn((300,*center.shape[1:]),generator=torch.Generator().manual_seed(seed))
    noise[0]=0
    first_order=noise.flatten(1)@a.T
    z0=forecast(model,h.expand(2,-1,-1),center)
    result=[]
    for arm in (0,1):
        linear=first_order[:,arm]
        chosen=linear.topk(30,largest=False).indices
        for radius in RADII:
            z=forecast(model,h.expand(300,-1,-1),center[arm]+radius*noise)
            dz=(z-z0[arm]).double()
            cross=2*(dz*(z0[arm]-g).double()).sum(-1)
            norm=dz.square().sum(-1)
            total=cross+norm
            actual=(z.double()-g.double()).square().sum(-1)-(z0[arm].double()-g.double()).square().sum(-1)
            torch.testing.assert_close(total,actual,rtol=1e-4,atol=1e-4)
            targets=[arr.topk(30,largest=False).indices.tolist() for arr in (total,cross,norm)]
            overlap=lambda x,y:len(set(x)&set(y))
            result.append(dict(radius=radius,arm=arm,linear_total=overlap(chosen.tolist(),targets[0]),
                               linear_cross=overlap(chosen.tolist(),targets[1]),
                               cross_total=overlap(targets[1],targets[0]),norm_total=overlap(targets[2],targets[0])))
    return result


def run(task):
    torch.set_num_threads(1)
    temp=load(OUT.parent/"first-hit"/task/"forecast.json")["temperature"]
    rows=[]
    model=None
    for cohort in ("suffix","rotated"):
        for p,r,plans,seeds,_,_ in islice(archive(task,cohort),4):
            if model is None:
                model=model_for(task,len(p["sd"])).requires_grad_(False)
            h,g,center,a,_=gradients(model,p,r["q"],plans,temp)
            rows.append(dict(task=task,group=r["group"],episode=r["episode"],cohort=cohort,
                             readings=compare(model,h,g,center,a,seeds[0])))
    dump(OUT/f"seed-scale-{task}.json",rows)


def report():
    rows=sum([load(OUT/f"seed-scale-{t}.json") for t in TASKS],[])
    w=weights(rows)
    w/=w.sum(1,keepdims=True)
    result={}
    for radius in RADII:
        result[radius]={}
        for key in ("linear_total","linear_cross","cross_total","norm_total"):
            values=[np.mean([v[key] for v in r["readings"] if v["radius"]==radius]) for r in rows]
            result[radius][key]=describe(w@values)
    dump(OUT/"seed-scale.json",dict(n=len(rows),results=result))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        run(sys.argv[1])
