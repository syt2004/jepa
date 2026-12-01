"""Can partial-goal failures localize wrong physical choices between unrelated goals?"""
from itertools import combinations
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from anchored_radius import branch
from action_moment import collect
from trace_offset import assemble,test_sets
from method_pilot import HERE


def auc(signal,wrong,right):
    # Compare within each reset pose only, respecting multiplicities of the disjoint goal pairs.
    agree=(1+np.sign(signal[:,:,None]-signal[:,None,:]))/2
    w=wrong[:,:,None]*right[:,None,:]
    return {"numerator":(w*agree).sum((1,2)).tolist(),"denominator":w.sum((1,2)).tolist()}


@torch.no_grad()
def run(task):
    model,x,_,ids,*_=assemble(task)
    sets=test_sets(task,set(ids))
    movement=F.normalize((x[:,3]-x[:,1]).double(),dim=1)
    v=movement[movement.norm(dim=1)>.5]
    out={}
    for name,case in sets.items():
        _,pre,prev,act,y,dist=case
        _,_,_,_,_,q,_,_=branch(model,task,case,immediate=True)
        n,k=act.shape[:2]
        raw=torch.cat([prev[:,None].expand(n,k,2,-1),act[:,:,None]],2)
        h=pre.repeat_interleave(k,0)
        ac=model.action_encoder(raw.flatten(0,1))
        clean=model.pred_proj.net[-1](collect(model,h,ac).float()).reshape_as(y).double()
        q,y=q.double(),y.double()
        cost=(q[:,:,None]-y[:,None]).square().mean(-1).numpy()
        better=(clean[:,:,None]-y[:,None]).square().mean(-1).numpy()
        r=(q[:,:,None]-y[:,None])@v.T
        t=(clean[:,:,None]-y[:,None])@v.T
        wrong=[];right=[];fix=[];fail=[]
        scores={key:[] for key in ("lost","violation","changed","mse","prediction_change")}
        for i,j in combinations(range(k),2):
            g,h=np.asarray(list(combinations([s for s in range(k) if s not in (i,j)],2))).T
            def sign(c):
                d=c[:,j]-c[:,i]
                return np.stack([d[:,g],d[:,h]],-1)
            truth=sign(dist)
            good=(truth[:,:,0]*truth[:,:,1]<0)&(np.abs(truth).min(-1)>.01)
            hits=lambda c: ((1+np.sign(sign(c))*np.sign(truth))/2).prod(-1)
            a,b=hits(cost),hits(better)
            wrong.append(((1-a)*good).sum(1));right.append((a*good).sum(1))
            # Among originally incorrect comparisons, distinguish those recovered by restoring the middle.
            fix.append(((1-a)*b*good).sum(1));fail.append(((1-a)*(1-b)*good).sum(1))
            pred=torch.stack([r[:,i,i].abs()>r[:,j,i].abs(),r[:,j,j].abs()>r[:,i,j].abs()],1)
            teacher=torch.stack([t[:,i,i].abs()>t[:,j,i].abs(),t[:,j,j].abs()>t[:,i,j].abs()],1)
            for key,score in (("lost",pred&~teacher),("violation",pred),("changed",pred!=teacher)):
                scores[key].append(score.double().mean((1,2)).numpy())
            scores["mse"].append((q[:,[i,j]]-y[:,[i,j]]).square().mean((1,2)).numpy())
            scores["prediction_change"].append((q[:,[i,j]]-clean[:,[i,j]]).square().mean((1,2)).numpy())
        wrong,right,fix,fail=[np.stack(s,1) for s in (wrong,right,fix,fail)]
        measures={}
        for key,val in scores.items():
            s=np.stack(val,1)
            measures[key]={"mistake":auc(s,wrong,right),"recovery":auc(s,fix,fail)}
        out[name]={"ids":case[0],"wrong":wrong.sum(1).tolist(),"corrected":fix.sum(1).tolist(),"auc":measures}
    (HERE/f"cert-decisions-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
