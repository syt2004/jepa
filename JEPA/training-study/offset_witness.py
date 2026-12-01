"""Use a factual prefix to estimate the consequence of an earlier error before any fork outcome."""
import json
import sys
import numpy as np
import torch
from trace_offset import test_sets,assemble
from balanced_response import alternative,center
from method_pilot import HERE
from motion_train import choose


@torch.no_grad()
def run(task):
    m,x,u,ids,_,_,F,R=assemble(task)
    layer=m.pred_proj.net[-1]
    sets=test_sets(task,set(ids))
    def base_paths(z,prev):
        a=m.action_encoder(prev)
        p1=m.predict(z[:,:1],a[:,:1])[:,-1:]
        h0=torch.cat([z[:,:1],p1],1)
        n0=m.predict(h0,a)[:,-1:]
        n1=m.predict(z[:,:2],a)[:,-1:]
        return torch.cat([h0,n0],1),torch.cat([z[:,:2],n1],1)
    def coefficient(delta,r):
        return (delta*r).sum(1)/delta.square().sum(1).clamp_min(1e-16)
    # Cross-episode constant fitted on original traces only, using the full sequence.
    train0,train1=base_paths(x[:,:3],u[:,:2])
    a=m.action_encoder(u)
    pred0=layer(F[:,-1].float())
    pred1=m.predict(train1,a)[:,-1]
    diff=(pred1-pred0).double()
    global_c=float((diff*R[:,-1]).sum()/diff.square().sum().clamp_min(1e-20))
    out={"train":ids.tolist(),"constant":global_c,"sets":{}}
    for tag,(groups,z,prev,acts,y,dist) in sets.items():
        h0,h1=base_paths(z,prev)
        middle=(h1[:,2]-h0[:,2]).double()
        c=coefficient(middle,(z[:,2]-h0[:,2]).double()).clamp(0,1)
        p0=layer(alternative(m,h0,prev,acts).float()).double()
        p1=layer(alternative(m,h1,prev,acts).float()).double()
        clean=layer(alternative(m,z,prev,acts).float()).double()
        step=p1-p0
        actual=y.double()-p0
        options={"native":p0,"reset":p1,"prefix":p0+c[:,None,None]*step,
                 "wrong":p0+c.roll(1)[:,None,None]*step,"mean":p0+c.mean()*step,
                 "train_mean":p0+min(1.,max(0.,global_c))*step,"all_real":clean}
        result={"ids":groups,"scale":c.tolist(),"scores":{}}
        signal=center(actual)
        movement=center(step)
        result["effect_dot"]=(movement*signal).sum((1,2)).tolist()
        result["effect_power"]=movement.square().sum((1,2)).tolist()
        for k,p in options.items():
            e=p-y.double()
            cost=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
            got,best=choose(cost,dist,True)
            result["scores"][k]={"effect":center(e).square().sum((1,2)).tolist(),
                                 "mse":e.square().mean((1,2)).tolist(),"regret":(got-best).mean(1).tolist()}
        out["sets"][tag]=result
    (HERE/f"offset-witness-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
