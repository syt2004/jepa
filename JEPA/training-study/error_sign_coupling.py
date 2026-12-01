"""Break only the temporal sign coupling of native teacher-forced errors.

The common-sign and independent-sign arms have exactly the same two-point
distribution of injected errors at each step. Enumerate every sign path.
"""
import itertools
import json
import sys

import numpy as np
import torch

from innovation_audit import HERE, ROOT, TASKS, model_for
from innovation_horizon import readout,transform,FIELD


def get_data(task,s):
    with np.load(ROOT/s/task/"observations.npz") as f:
        n=len(f["eps"])
        endpoint=transform(task,f[FIELD[task]][:2*n].reshape(n,2,-1)[:,1])
        return (torch.from_numpy(f["anchors"]),torch.tensor((f["actions"]-f["mean"])/f["sd"],
                dtype=torch.float32).reshape(n,5,-1),f["eps"],torch.from_numpy(endpoint).double())


def errors(m,z,ac):
    return torch.stack([m.predict(z[:,max(0,j-2):j+1],ac[:,max(0,j-2):j+1])[:,-1]-z[:,j+1] for j in range(5)],dim=1)


@torch.inference_mode()
def diagnostic(m,z,ac,e,injected,dec,physical_bias):
    # Tree expansion avoids recomputing a shared prefix for different suffixes.
    n=len(z)
    paths=z[:,:1]
    out={}
    signs=[()]
    for j in range(5):
        span=paths[:,-3:]
        acts=ac[:,max(0,j-2):j+1].repeat(len(signs),1,1)
        pred=m.predict(span,acts)[:,-1]
        centered=pred-e[:,j].repeat(len(signs),1)
        assert centered.shape==pred.shape
        children=[]
        new_signs=[]
        for sign in (-1,1):
            nxt=centered+sign*injected[:,j].repeat(len(signs),1)
            children.append(torch.cat([paths,nxt[:,None]],dim=1))
            new_signs.extend(s+(sign,) for s in signs)
        paths=torch.cat(children)
        signs=new_signs
        diff=(paths[:,-1].reshape(len(signs),n,-1)-z[:,j+1]).double()
        def score(x):
            a=x.square().mean(-1).numpy()
            return {key:val.tolist() for key,val in
                    (("coherent",(a[0]+a[-1])/2),("independent",a.mean(0)),("native_sign",a[-1]),("negative",a[0]))}
        out[j+1]={"latent":score(diff),"task_coordinates":score(diff@dec)}
        if j==4:
            out[j+1]["recorded_endpoint"]=score(diff@dec+physical_bias)
    if torch.equal(injected,e):
        factual=z[:,:1]
        for j in range(5):
            nxt=m.predict(factual[:,-3:],ac[:,max(0,j-2):j+1])[:,-1:]
            factual=torch.cat([factual,nxt],dim=1)
        torch.testing.assert_close(paths.reshape(len(signs),n,6,-1)[-1],factual,atol=3e-5,rtol=2e-5)
    return out


@torch.inference_mode()
def run(task):
    z,u,ids,_=get_data(task,"prospective")
    m=model_for(task,u.shape[-1]//5)
    bias=errors(m,z,m.action_encoder(u)).mean(0)
    test=[get_data(task,s) for s in ("timing","replication")]
    ids=np.concatenate([p[2] for p in test])
    dec,intercept,scale,_=readout(task,set(ids//101 if task=="pusht" else ids))
    dec=torch.from_numpy(dec)
    blocks=[]
    for z,u,g,endpoint in test:
        ac=m.action_encoder(u)
        e=errors(m,z,ac)
        phys=z[:,-1].double()@dec+torch.from_numpy(intercept)-endpoint/torch.from_numpy(scale)
        blocks.append({k:diagnostic(m,z,ac,e,v,dec,phys) for k,v in (("raw",e),("demeaned",e-bias))})
    rng=np.random.default_rng(19731)
    boot=np.hstack([np.vstack([np.ones(len(p[2])),rng.multinomial(len(p[2]),np.full(len(p[2]),1/len(p[2])),4000)]) for p in test])
    result={}
    for kind in blocks[0]:
        result[kind]={}
        for h in blocks[0][kind]:
            stats={}
            for space in blocks[0][kind][h]:
                def total(key):
                    return boot@np.concatenate([b[kind][h][space][key] for b in blocks])
                r=1-total("independent")/total("coherent")
                stats[space]=[float(r[0]),*np.quantile(r[1:],[.025,.975]).tolist()]
            result[kind][h]=stats
    (HERE/f"coupling-{task}.json").write_text(json.dumps(dict(groups=ids.tolist(),estimates=result,rows=blocks)))
    print(task,result["raw"][5],result["demeaned"][5],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:] or TASKS:
        run(task)
