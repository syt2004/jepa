"""Keep or reselect a factual training correction on the next imagined step."""
import json
import sys
from itertools import combinations
import numpy as np
import torch
from torch.nn.functional import normalize

from action_gradient_transfer import summarize as reduction
from action_moment import collect
from action_plane_summary import summarize as accuracy
from method_pilot import HERE,ROOT,model_for,panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def split_shift(native, modified, actual, physical):
    p, q, y = (v.reshape_as(actual).double() for v in (native,modified,actual))
    change=q-p
    common=change.mean(1,keepdim=True)
    relative=change-common
    def cost(x):
        return (x[:,:,None]-y[:,None]).square().mean(-1)
    def energy(x):
        return x.square().mean((1,2))
    original=energy(p-y)
    shifts={"full":change,"common":common,"relative":relative}
    scores={"native":[pair_metrics(cost(p).numpy(),physical)]}
    gains={}
    for name,shift in shifts.items():
        scores[name]=[pair_metrics(cost(p+shift).numpy(),physical)]
        gains[name]=original-energy(p+shift-y)
    torch.testing.assert_close(gains["full"],gains["common"]+gains["relative"])
    n,k,d=y.shape
    i,j,g,h=np.array([(i,j,g,h) for i,j in combinations(range(k),2)
                      for g,h in combinations([a for a in range(k) if a not in (i,j)],2)]).T
    def switch(x):
        m=x[:,j]-x[:,i]
        idx=np.arange(len(i))
        return m[:,idx,g]-m[:,idx,h]
    measured=switch(cost(q))-switch(cost(p))
    expected=-2*((relative[:,j]-relative[:,i])*(y[:,g]-y[:,h])).mean(-1)
    torch.testing.assert_close(measured,expected,atol=1e-12,rtol=1e-8)
    torch.testing.assert_close(switch(cost(p+common)),switch(cost(p)),atol=1e-12,rtol=1e-8)
    # Both decisions can be correct only if the preference changes in the right direction.
    # Its distance to the correct halfspace is exact for independently movable endpoints.
    pg=np.stack([physical[:,j,g]-physical[:,i,g],physical[:,j,h]-physical[:,i,h]],-1)
    eligible=torch.from_numpy((pg.prod(2)<0)&(np.abs(pg).min(2)>.01))
    sign=torch.from_numpy(np.sign(pg[:,:,0]-pg[:,:,1]))
    margin=switch(cost(p))*sign
    wrong=eligible&(margin<0)
    goal_norm=(y[:,g]-y[:,h]).norm(dim=2)
    required=margin.abs()*d / (2*(2.**.5)*goal_norm.clamp_min(1e-15))
    full_budget=change.flatten(1).norm(dim=1)[:,None]
    contrast_budget=relative.flatten(1).norm(dim=1)[:,None]
    best=(2*(2.**.5)/d)*goal_norm*full_budget
    torch.testing.assert_close((margin+best>0)&wrong,(required<full_budget)&wrong)
    original_both=scores["native"][0]
    ceiling={"eligible":int(eligible.sum()),"wrong_orientation":int(wrong.sum()),
             "wrong_both_including_ties":float(sum(original_both["trials"])-sum(original_both["correct"])),
             "reachable_using_full_budget":int((wrong&(required<full_budget)).sum()),
             "reachable_using_relative_budget":int((wrong&(required<contrast_budget)).sum()),
             "fixed_by_actual_shift":int((wrong&(switch(cost(q))*sign>0)).sum()),
             "lost_by_actual_shift":int(((margin>0)&eligible&(switch(cost(q))*sign<0)).sum())}
    # Equal per-start budget allows a small informative action component to show itself.
    per_start_scale=(energy(change)/energy(relative).clamp_min(1e-22)).sqrt()
    magnified=relative*per_start_scale[:,None,None]
    centered_error=(y-p)-(y-p).mean(1,keepdim=True)
    branch_den=energy(centered_error)
    branch_scores={}
    all_scores={"native":scores["native"]}
    for name,move in {"actual":magnified,"opposite":-magnified}.items():
        all_scores[name]=[pair_metrics(cost(p+move).numpy(),physical)]
        branch_scores[name]=energy(centered_error-move)
    mismatch_scores=[]
    mismatch_errors=[]
    for offset in range(1,k):
        shuffled=magnified.roll(offset,1)
        mismatch_errors.append(energy(centered_error-shuffled))
        mismatch_scores.append(pair_metrics(cost(p+shuffled).numpy(),physical))
    all_scores["wrong_action"]=mismatch_scores
    mismatch=torch.stack(mismatch_errors).mean(0)
    # Best unconstrained scalar is diagnostic only. Learn its sign on half the commands,
    # and measure on held-out commands after subtracting each half's *own* mean.
    def centered(v):
        return v-v.mean(1,keepdim=True)
    chosen=[]
    oracle=[]
    pooled=[]
    permutations=np.random.default_rng(731).permutation(k)
    sides=(permutations[::2],permutations[1::2])
    for fit,test in (sides,sides[::-1]):
        def inner(group):
            ref=centered((y-p)[:,group])
            r=centered(relative[:,group])
            return (r*ref).mean((1,2)),energy(r)
        cross,den=inner(fit)
        # A sign test with matched amplitude; only labels in the fit half select its sign.
        val,unit=inner(test)
        sz=per_start_scale
        chosen.append(2*val*cross.sign()*sz-unit*sz.square())
        oracle.append(2*val.abs()*sz-unit*sz.square())
        pooled.append(energy(centered((y-p)[:,test])))
    action_test={"median_scale":float(per_start_scale.median()),"large_vs_native":reduction(branch_den-branch_scores["actual"],branch_den),
                 "large_vs_wrong_action_common_den":reduction(mismatch-branch_scores["actual"],branch_den),
                 "large_physical":accuracy(all_scores,"native"),
                 "large_vs_wrong_physical":accuracy(all_scores,"wrong_action")["actual"],
                 "sign_from_other_actions":reduction(torch.stack(chosen).mean(0),torch.stack(pooled).mean(0)),
                 "sign_from_scored_actions":reduction(torch.stack(oracle).mean(0),torch.stack(pooled).mean(0))}
    return {"common_energy_pct":float(100*energy(common).sum()/energy(change).sum()),"action_test":action_test,
            "orientation_ceiling":ceiling,
            "total_mse_gain":{k:reduction(v,original) for k,v in gains.items()},
            "physical_gap":accuracy(scores,"native"),
            "relative_effect_on_switch_rms_pct":float(100*measured.square().sum().sqrt()/
                                                      switch(cost(p)).square().sum().sqrt())}


@torch.no_grad()
def run(task):
    blocks=[panel(task,ROOT/folder/task/"observations.npz") for folder in ("prospective","timing","replication")]
    z,u=[torch.cat([b[i] for b in blocks]) for i in (0,1)]
    ids=np.concatenate([b[2] for b in blocks])
    tests=test_sets(task,set(ids))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    bank=collect(m,z[:,:2],m.action_encoder(u[:,:2])).float()
    diff=z[:,2]-head(bank)
    rho=.1*diff.norm(dim=1).median()
    dirs=normalize(diff,dim=1)
    keys=bank/bank.square().sum(1,keepdim=True)
    unit=normalize(bank,dim=1)
    def pick(features):
        return (normalize(features,dim=1)@unit.T).argmax(1)
    def move(features,idx):
        return rho*(features*keys[idx]).sum(1,keepdim=True)*dirs[idx]
    result={"train":ids.tolist(),"held":{k:v[0] for k,v in tests.items()},"panels":{}}
    for tag,(_,h,prev,act,y,phys) in tests.items():
        n,k,_=y.shape
        f=collect(m,h[:,:2],m.action_encoder(prev)).float()
        idx=pick(f)
        p=head(f)
        mid=p+move(f,idx)
        index=idx.repeat_interleave(k)
        commands=m.action_encoder(torch.cat((prev.repeat_interleave(k,0),act.flatten(0,1)[:,None]),1))
        def sec(middle):
            context=torch.cat((h[:,:2],middle[:,None]),1).repeat_interleave(k,0)
            return collect(m,context,commands).float()
        raw=sec(p)
        corrected=sec(mid)
        base=head(raw)
        middle_only=head(corrected)
        last_choice=pick(corrected)
        shared_delta=move(corrected,index)
        # Match the magnitude of the second correction when only its direction is reselected.
        rematched=shared_delta.norm(dim=1,keepdim=True)*dirs[last_choice]
        results={"native":base,"middle_only":middle_only,"last_only":base+move(raw,index),
                 "both":middle_only+shared_delta,"reselect":middle_only+move(corrected,last_choice),
                 "reselect_same_length":middle_only+rematched,
                 "repeat_vector":middle_only+move(f,idx).repeat_interleave(k,0)}
        scores,errors={},{}
        for name,q in results.items():
            q=q.reshape_as(y).double()
            costs=(q[:,:,None]-y[:,None].double()).square().mean(-1)
            scores[name]=[pair_metrics(costs.numpy(),phys)]
            errors[name]=(q-y).square().mean((1,2))
        result["panels"][tag]={"same_neighbor":float((index==last_choice).float().mean()),
            "vs":{key:{"physical":accuracy(scores,key)["both"],"mse":reduction(errors[key]-errors["both"],errors[key])}
                  for key in results if key!="both"}}
        if "--split" in sys.argv:
            result["panels"][tag]["shift"]=split_shift(base,results["both"],y,phys)
    stem="neighbor-write-components" if "--split" in sys.argv else "neighbor-write-rollout"
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,result["panels"]["natural"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in [arg for arg in sys.argv[1:] if not arg.startswith("--")]:
        run(name)
