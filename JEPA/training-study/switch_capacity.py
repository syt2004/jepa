"""Measure attainable physical reversals for fixed candidate differences and an oracle action offset."""
import json
import sys
from itertools import combinations
import numpy as np
import torch
from anchored_radius import branch
from method_pilot import HERE
from trace_offset import assemble,test_sets


def capacity(p,y,dist):
    # One oracle threshold per action pair and reset; it must serve ALL held-out goals.
    cost=(p.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
    n,k=y.shape[:2]
    out=np.zeros((n,4))
    for i,j in combinations(range(k),2):
        keep=[g for g in range(k) if g not in (i,j)]
        pred=cost[:,j,keep]-cost[:,i,keep]
        phys=dist[:,j,keep]-dist[:,i,keep]
        for ix,(s,t) in enumerate(zip(pred,phys)):
            pos,neg=s[t>.01],s[t<-.01]
            trials=len(pos)*len(neg)
            if not trials:
                continue
            def hits(bound):
                return ((np.sign(pos-bound)+1)/2).sum()*((1-np.sign(neg-bound))/2).sum()
            vals=np.unique(np.r_[pos,neg])
            cuts=np.r_[-np.inf,vals,(vals[1:]+vals[:-1])/2,np.inf]
            upper=max(hits(bound) for bound in cuts)
            # Upper if each pair of goals got its own threshold, with independent
            # fair tie-breaking when both projected scores coincide.
            pairwise=((pos[:,None]>neg).sum()+.25*(pos[:,None]==neg).sum())
            assert hits(0)<=upper+1e-8 and upper<=pairwise+1e-8
            out[ix]+=[trials,hits(0),upper,pairwise]
    return {k:v.tolist() for k,v in zip(("trials","correct","threshold","each_pair"),out.T)}


@torch.no_grad()
def run(task):
    m,_,_,ids,*_=assemble(task)
    sets=test_sets(task,set(ids))
    panels={"follow":sets["natural"],**{"fork_"+k:v for k,v in sets.items()}}
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as d:
            panels["confirmation"]=(d["ids"].tolist(),*(torch.from_numpy(d[k]) for k in ("pre","prefix","branches","end")),d["dist"])
    result={}
    for tag,panel in panels.items():
        ids,pre,prev,act,x,dist=panel
        immediate=tag.startswith("fork_")
        _,_,_,dist,_,p,y,_=branch(m,task,panel,tag=="confirmation",immediate)
        n,k=act.shape[:2]
        if immediate:
            history=pre.repeat_interleave(k,0)
            acts=torch.cat((prev.repeat_interleave(k,0),act.reshape(n*k,1,-1)),1)
        else:
            src="motion-follow-confirm" if tag=="confirmation" else "aligned-follow" if task=="reacher" else "motion-follow"
            with np.load(HERE/f"{src}-{task}.npz") as d:
                np.testing.assert_array_equal(ids,d["ids"])
                last=torch.from_numpy(d["action"]).repeat_interleave(k,0)
            history=torch.cat((pre[:,1:].repeat_interleave(k,0),x.reshape(n*k,1,-1)),1)
            acts=torch.cat((prev[:,-1:].repeat_interleave(k,0),act.reshape(n*k,1,-1),last),1)
        mid_true=m.predict(history,m.action_encoder(acts))[:,-1].reshape_as(y)
        result[tag]={"ids":ids,**{key:capacity(v,y,dist) for key,v in (("native",p),("middle",mid_true),("end",y))}}
    (HERE/f"switch-capacity-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
