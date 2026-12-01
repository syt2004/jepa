"""Test whether the next factual image adjudicates target-side rank reversals."""
from itertools import combinations
import json
import sys

import numpy as np
import torch

from goal_log_odds import rollout
from method_pilot import HERE,model_for
from target_bisector import cost
from trace_offset import test_sets


def result(sign,orig,new,truth,mask,w):
    good=(sign==truth)&mask
    den=mask.sum(1)
    def diff(ref):
        d=good.sum(1)-((ref==truth)&mask).sum(1)
        total=w@den
        v=100*(w@d)[total>0]/total[total>0]
        return [float(100*d.sum()/den.sum()),*np.quantile(v,[.025,.975]).tolist()]
    return {"correct":int(good.sum()),"eligible":int(mask.sum()),
            "gain_over_move":diff(new),"gain_over_keep":diff(orig)}


@torch.no_grad()
def study(task):
    ids,h,pre,act,y,phys=test_sets(task,set())["natural"]
    m=model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
    tag="aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{tag}-{task}.npz") as arr:
        np.testing.assert_array_equal(arr["ids"],ids)
        next_goal=arr["end"].astype(float)
        last=torch.from_numpy(arr["action"])
        later_phys=arr["dist"]
    n,k,d=y.shape
    p=rollout(m,h,pre,act)
    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    cmds=torch.cat((pre.repeat_interleave(k,0),act.flatten(0,1)[:,None]),1)
    observed=m.predict(h.repeat_interleave(k,0),m.action_encoder(cmds))[:,-1].reshape_as(p).double().numpy()
    def forward_after(mid,p,command):
        hist=torch.cat((h[:,1:2,None].expand(-1,-1,k,-1).transpose(1,2),
                        mid[:,None,None].expand(-1,k,-1,-1),p[:,:,None]),2).flatten(0,1)
        cmds=torch.cat((pre[:,-1:].repeat_interleave(k,0),act.flatten(0,1)[:,None],command.repeat_interleave(k,0)),1)
        return m.predict(hist,m.action_encoder(cmds))[:,-1].reshape_as(p).double().numpy()
    after=forward_after(mid,p,last)
    p=p.double().numpy()
    y=y.double().numpy()
    i,j,g=np.array([(i,j,g) for i,j in combinations(range(k),2) for g in range(k) if g not in (i,j)]).T
    def gap(c):
        return c[:,j,g]-c[:,i,g]
    orig=gap(cost(p,y))
    final=gap(cost(p,p))
    truth=np.sign(gap(phys))
    margin=gap(phys)
    future_vote=gap(cost(after,next_goal))
    votes={"observed_future":future_vote,"predicted_future":gap(cost(after,after)),
           "observed_prefix_actual_goal":gap(cost(observed,y)),
           "observed_prefix_predicted_goal":gap(cost(observed,observed)),
           "current_real_all_images":gap(cost(y,y)),
           "larger_current_margin":np.where(np.abs(final)>np.abs(orig),final,orig),
           "other_goal":gap(cost(after,np.roll(next_goal,1,axis=1))),
           "real_all_future_images":gap(cost(next_goal,next_goal)),"future_physical":gap(later_phys)}
    w=np.random.default_rng(18354).multinomial(n,np.full(n,1/n),5000)
    # Signed distance to the perpendicular bisector in embedding units. When the
    # temporal readings conflict, agreement can be restored with the smallest
    # squared displacement by changing the one with smaller absolute distance.
    def range_normalize(marg,cands):
        size=np.linalg.norm(cands[:,i]-cands[:,j],axis=-1)
        return marg/np.maximum(size,1e-10)
    signed_now=range_normalize(orig,p)
    signed_next=range_normalize(future_vote,after)
    curr=np.sign(signed_now)
    fut=np.sign(signed_next)
    choose_next=np.abs(signed_next)>np.abs(signed_now)
    phys_future=np.sign(gap(later_phys))
    out={"ids":ids,"tests":{},"common_suffix":{}}
    for threshold in (.01,.25):
        eligible=(np.abs(margin)>threshold)&(np.abs(gap(later_phys))>threshold)
        disagreement=eligible&(curr*fut<0)
        stay=truth==phys_future
        out["common_suffix"][str(threshold)]={
            "physics_kept":int((stay&eligible).sum()),"eligible":int(eligible.sum()),
            "conflict_physics_kept":int((stay&disagreement).sum()),"conflicting":int(disagreement.sum()),
            "stronger_on_present":result(np.where(choose_next,fut,curr),curr,fut,truth,disagreement,w),
            "stronger_on_future":result(np.where(choose_next,fut,curr),curr,fut,phys_future,disagreement,w),
            "earlier_correct_on_present":int(((curr==truth)&disagreement).sum()),
            "later_correct_on_future":int(((fut==phys_future)&disagreement).sum())}
    for t in (.5,1.):
        moved=np.sign((1-t)*orig+t*final)
        old=np.sign(orig)
        for threshold in (.01,.25):
            mask=(np.abs(margin)>threshold)&(old*moved<0)
            rows={}
            for name,v in votes.items():
                # Remain at the original verdict if the witness ties.
                decision=np.where(v==0,old,np.sign(v))
                rows[name]=result(decision,old,moved,truth,mask,w)
            rows["keep"]=result(old,old,moved,truth,mask,w)
            rows["move"]=result(moved,old,moved,truth,mask,w)
            out["tests"][f"{t}-{threshold}"]=rows
    (HERE/f"later-target-vote-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["tests"]["1.0-0.01"]["observed_future"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task_arg in sys.argv[1:]:
        study(task_arg)
