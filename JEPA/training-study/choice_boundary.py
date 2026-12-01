"""Preserve the action-pair bisector when a recorded middle frame is replaced by a prediction."""
import json
import sys
import time
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

from method_pilot import HERE,ROOT,TASKS,SEEDS,model_for,panel
from transition_plans import rank


def pair_values(endpoints,goals,normalize):
    u,v=endpoints.unbind(1)
    d=v-u
    if normalize:
        d=F.normalize(d,dim=-1,eps=1e-8)
    return (d*((u+v)/2)).sum(-1,keepdim=True)-d@goals.T


@torch.no_grad()
def branch_test(data,action,predict):
    tensors={k:torch.from_numpy(data[k]) for k in ("pre","end","prefix","branches")}
    z,goals=tensors["pre"],tensors["end"]
    n,k=goals.shape[:2]
    pre=action(tensors["prefix"])
    alternatives=action(tensors["branches"])
    mid=predict(z[:,:2],pre)[:,-1]
    a=torch.cat([pre[:,None].expand(n,k,2,-1),alternatives[:,:,None]],2).flatten(0,1)
    signals={}
    for name,m in (("observed",z[:,2]),("imagined",mid)):
        ctx=torch.cat([z[:,:2],m[:,None]],1)
        ctx=ctx[:,None].expand(n,k,3,-1).flatten(0,1)
        out=torch.cat([predict(h,acts)[:,-1] for h,acts in zip(ctx.split(64),a.split(64))]).reshape(n,k,-1)
        signals[name]=(out[:,:,None]-goals[:,None]).square().mean(-1).double().numpy()
    # Held-goal triplets: no candidate's own successor can serve as the goal of a tested pair.
    indices=np.asarray([(i,j,g) for i,j in combinations(range(k),2) for g in range(k) if g not in (i,j)]).T
    i,j,g=indices
    diff=lambda cost:cost[:,i,g]-cost[:,j,g]
    truth=diff(data["dist"])
    # A 1% difference in native task-tolerance units removes numerical ties.
    valid=np.abs(truth)>.01
    scores={key:np.sign(diff(v)) for key,v in signals.items()}
    sign=np.sign(truth)
    def hit(s,t):
        return ((1+s*t)*.5*valid).sum(1)
    out={"eligible":valid.sum(1).tolist(),
            "observed":hit(scores["observed"],sign).tolist(),"imagined":hit(scores["imagined"],sign).tolist(),
            "agreement":hit(scores["observed"],scores["imagined"]).tolist(),
            "middle_mse":(mid-z[:,2]).square().mean(-1).tolist()}
    from_imagined=(1-scores["imagined"]*sign)*.5
    from_observed=(1-scores["observed"]*sign)*.5
    improvement=(from_imagined-from_observed)*valid
    out["corrected"]=improvement.clip(min=0).sum(1).tolist()
    out["spoiled"]=(-improvement).clip(min=0).sum(1).tolist()
    out["physical_regret"]={k:((1-s*sign)*.5*valid*np.abs(truth)).sum(1).tolist() for k,s in scores.items()}
    exclude=np.eye(k,dtype=bool)[None]
    best=np.where(exclude,np.inf,data["dist"]).min(axis=1)
    out["top_regret"]={}
    for method,cost in signals.items():
        chosen=np.where(exclude,np.inf,cost).argmin(axis=1)
        realized=np.take_along_axis(data["dist"],chosen[:,None],axis=1)[:,0]
        out["top_regret"][method]=(realized-best).mean(1).tolist()
    return out


def native_audit(task):
    with np.load(HERE/f"choice-branches-{task}.npz") as f:
        data=dict(f)
    m=model_for(task,data["prefix"].shape[-1]//5).eval().requires_grad_(False)
    rows=branch_test(data,m.action_encoder,m.predict)
    (HERE/f"choice-oracle-{task}.json").write_text(json.dumps({"ids":data["ids"].tolist(),"rows":rows},allow_nan=False))


def run(task,branch_only=False,grounded=False,local=False,search=False,targeted=False,segment=False):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    layer=m.pred_proj.net[-1]
    initial={k:v.clone() for k,v in layer.state_dict().items()}
    def feat(x,a):
        h=m.predictor(x,a)
        return m.pred_proj.net[:-1](h.flatten(0,1)).reshape(len(x),x.shape[1],-1)
    def predict(x,a):
        return layer(feat(x,a))
    panels={s:panel(task,HERE/f"{prefix}-{task}.npz") for s,prefix in (("A","separation-holdout"),("B","fresh"))}
    experiment="choice-targeted" if targeted else "choice-searched" if search else "choice-local" if local else "choice-grounded" if grounded else "choice-boundary"
    path=HERE/f"{segment if segment else experiment}-{task}.json"
    pack={"train":ids.tolist(),"ids":{s:p[2].tolist() for s,p in panels.items()},"arms":{}}
    if path.exists():
        saved=json.loads(path.read_bytes())
        assert all(saved[k]==pack[k] for k in ("train","ids"))
        pack=saved
    branch_path=HERE/f"choice-branches-{task}.npz"
    data=None
    if branch_path.exists():
        with np.load(branch_path) as f:
            data=dict(f)
        assert data["ids"].tolist()==pack["ids"]["B"]
    if branch_only:
        assert data is not None
    if segment=="segment-validation":
        with np.load(HERE/f"segment-validation-branches-{task}.npz") as f:
            validation=dict(f)
        assert not set(validation["ids"])&set(pack["train"]+pack["ids"]["B"]+pack["ids"]["A"])
        pack["validation_ids"]=validation["ids"].tolist()
    if targeted:
        from choice_challenge import generate
        pools={}
        for adaptive,filename in ((False,"choice-challenge"),(True,"choice-backtrack")):
            _,challenge_ids,pool=generate(task,adaptive)
            physics=json.loads((HERE/f"{filename}-{task}.json").read_bytes())
            assert challenge_ids==physics["ids"]==data["ids"].tolist()
            for direction,row in pool.items():
                assert row["student_prefers_alt"]==physics["arms"][direction]["student_prefers_alt"]
                pools[("search_" if adaptive else "fixed_")+direction]=torch.from_numpy(row["action"])
    @torch.no_grad()
    def stress():
        pre=torch.from_numpy(data["pre"])
        a=m.action_encoder(torch.from_numpy(data["prefix"]))
        h=predict(pre[:,:2],a)[:,-1]
        ctx=torch.cat([pre[:,:2],h[:,None]],1)
        goal=torch.from_numpy(data["end"][:,0])
        def cost(raw):
            out=predict(ctx,torch.cat([a,m.action_encoder(raw[:,None])],1))[:,-1]
            return (out-goal).square().mean(1)
        logged=cost(torch.from_numpy(data["branches"][:,0]))
        return {k:(cost(actions)-logged).tolist() for k,actions in pools.items()}
    assert all(not set(p[2]).intersection(ids) for p in panels.values())
    @torch.no_grad()
    def score():
        result={}
        for s,(tz,tu,_) in panels.items():
            state=tz[:,:1]
            aa=m.action_encoder(tu)
            for j in range(5):
                new=predict(state[:,-3:],aa[:,max(0,j-2):j+1])[:,-1:]
                state=torch.cat([state,new],1)
            result[s]=(state[:,1:]-tz[:,1:]).square().mean(-1).T.tolist()
        return result
    def save():
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(pack,allow_nan=False))
        for attempt in range(7):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt==6:
                    raise
                time.sleep(.1*2**attempt)
    if "native" not in pack:
        pack["native"]={"mse":score(),"plans":rank(task,m.action_encoder,predict)}
    if data is not None and "branches" not in pack["native"]:
        pack["native"]["branches"]=branch_test(data,m.action_encoder,predict)
        save()
    if targeted and "stress" not in pack["native"]:
        pack["native"]["stress"]=stress()
        save()
    ac=m.action_encoder(u)
    x=torch.stack([z[:,off:off+4] for off in range(3)],1).flatten(0,1)
    a=torch.stack([ac[:,off:off+3] for off in range(3)],1).flatten(0,1)
    rawlast=torch.stack([u[:,off+2] for off in range(3)],1).flatten(0,1)
    lo,hi=u.amin((0,1)),u.amax((0,1))
    clean_h=feat(x[:,:3],a)
    goals=z[:,-1]
    for seed in SEEDS:
        arms=("crossing","any_violation","wrong_gate") if grounded else ("one","two","boundary","margin","endpoint","shuffled")
        if local:
            arms=("opposed","steepest","mispaired") if search else ("opposed","steepest","random","mispaired","ungated")
        if targeted:
            arms=("one","opposed","steepest")
        if segment:
            arms=("goals","goals_shuffle","quartic") if segment=="two-goals" else ("segment","shuffle","size","two")
            if segment=="segment-validation":
                arms=("two","goals","goals_shuffle","quartic")
            elif segment=="branch-anchor":
                arms=("two","relative","wrong","absolute","double")
            elif segment=="prefix-anchor":
                arms=("two","relative","shuffled","endpoint","grounded")
        for arm in arms:
            runs=pack["arms"].setdefault(arm,{})
            if str(seed) in runs and (data is None or "branches" in runs[str(seed)]):
                continue
            layer.load_state_dict(initial)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            sampler=torch.Generator().manual_seed(seed+315)
            donor=torch.Generator().manual_seed(seed+19013)
            activation=[]
            conflict=[]
            radii=[]
            for step in range(48):
                ix=torch.randint(len(x),(16,),generator=sampler)
                # Sample another episode without rejection, never the source demonstration.
                other=((ix//3+torch.randint(1,len(ids),(16,),generator=donor))%len(ids))*3+ix%3
                xx=x[ix]
                act=a[ix]
                pred=layer(clean_h[ix])
                loss=(pred-xx[:,1:]).square().mean()
                mid=pred[:,1]
                if segment=="prefix-anchor":
                    from branch_anchor import prefix_loss
                    loss=loss+prefix_loss(predict,xx,act,a[other,2],arm)
                elif segment=="branch-anchor":
                    from branch_anchor import loss as anchor_loss
                    loss=loss+anchor_loss(predict,xx,act,a[other,1],arm)
                elif segment:
                    from segment_supervision import segment_loss
                    ctx=torch.cat([xx[:,:2],mid[:,None]],1)
                    endpoint=predict(ctx,act)[:,-1]
                    loss=loss+segment_loss(endpoint,xx[:,3],xx[:,2],arm)
                elif arm=="two":
                    ctx=torch.cat([xx[:,:2],mid[:,None]],1)
                    loss=loss+(predict(ctx,act)[:,-1]-xx[:,3]).square().mean()
                elif arm!="one":
                    if local:
                        controls=rawlast[ix].detach().repeat(2,1).requires_grad_()
                        ctx=torch.cat([xx[:,:3],torch.cat([xx[:,:2],mid.detach()[:,None]],1)])
                        ae=torch.cat([act[:,:2].repeat(2,1,1),m.action_encoder(controls[:,None])],1)
                        terminal=F.linear(feat(ctx,ae)[:,-1],layer.weight.detach(),layer.bias.detach())
                        criterion=(terminal-xx[:,3].repeat(2,1)).square().mean(1).sum()
                        action_grad,=torch.autograd.grad(criterion,controls)
                        ga,gb=F.normalize(action_grad.detach(),dim=1,eps=1e-15).chunk(2)
                        direction=F.normalize(ga-gb,dim=1,eps=1e-12)
                        if arm=="steepest":
                            direction=-gb
                        elif arm=="random":
                            direction=F.normalize(torch.randn(gb.shape,generator=donor),dim=1)
                        elif arm=="mispaired":
                            direction=direction.roll(1,0)
                        conflict.append(float(((ga-gb).norm(dim=1)/2).mean()))
                        if search:
                            with torch.no_grad():
                                # Largest admissible finite step along the predetermined direction.
                                radii_grid=torch.tensor([.25,.0625,.015625,.00390625,.0009765625])
                                candidates=(rawlast[ix][None]+radii_grid[:,None,None]*np.sqrt(u.shape[-1])*direction[None]).clamp(lo,hi)
                                count=len(radii_grid)
                                test_a=m.action_encoder(candidates.repeat(1,2,1).flatten(0,1)[:,None])
                                test_a=torch.cat([act[:,:2].repeat(2*count,1,1),test_a],1)
                                hh=feat(ctx.repeat(count,1,1),test_a)[:,-1]
                                end=F.linear(hh,layer.weight.detach(),layer.bias.detach()).reshape(count,2,len(ix),-1)
                                change=(end-xx[None,None,:,3]).square().mean(-1)-(terminal.detach().reshape(2,len(ix),-1)-xx[None,:,3]).square().mean(-1)
                                valid=(change[:,0]>0)&(change[:,1]<0)
                                first=valid.long().argmax(0)
                                found=valid.any(0)
                                proposed=torch.where(found[:,None],candidates[first,torch.arange(len(ix))],rawlast[ix])
                                radii.append(torch.where(found,radii_grid[first],0).tolist())
                        else:
                            proposed=(rawlast[ix]+.25*np.sqrt(u.shape[-1])*direction).clamp(lo,hi)
                        alt=m.action_encoder(proposed[:,None])
                    else:
                        alt=a[other,2:3]
                    aa=torch.stack([act,torch.cat([act[:,:2],alt],1)],1).flatten(0,1)
                    def two_outputs(state):
                        ctx=torch.cat([xx[:,:2],state[:,None]],1).repeat_interleave(2,0)
                        h=feat(ctx,aa)[:,-1]
                        return F.linear(h,layer.weight.detach(),layer.bias.detach()).reshape(len(xx),2,-1)
                    with torch.no_grad():
                        teacher=two_outputs(xx[:,2])
                    student=two_outputs(mid)
                    if grounded or local:
                        # Its observed action reached this exact goal; alternative actions may tie.
                        # A positive signed distance places the goal on the recorded action's side.
                        def achieved(endpoints):
                            left,right=endpoints.unbind(1)
                            return (F.normalize(right-left,dim=1,eps=1e-8)*((right+left)/2-xx[:,3])).sum(1)
                        clean=achieved(teacher)
                        signed=achieved(student)
                        valid=clean>0
                        if arm=="wrong_gate":
                            valid=valid.roll(1,0)
                        elif arm in ("any_violation","ungated"):
                            valid=torch.ones_like(valid)
                        activation.append(int(((signed<0)&valid).sum()))
                        aux=((-signed).clamp_min(0).square()*valid).mean()
                    elif arm=="endpoint":
                        aux=(student-teacher).square().mean()
                    else:
                        normalize=arm!="margin"
                        target=pair_values(teacher,goals,normalize)
                        if arm=="shuffled":
                            target=target.roll(1,0)
                        aux=(pair_values(student,goals,normalize)-target).square().mean()
                    grad,=torch.autograd.grad(aux,mid,retain_graph=True)
                    # Compare directions at identical batch gradient budget before Adam and clipping.
                    ref=(mid.detach()-xx[:,2])*(2/pred.numel())
                    step_grad=grad.detach()*(ref.norm()/grad.norm().clamp_min(1e-20))
                    loss=loss+(mid*step_grad).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            layer.requires_grad_(False)
            meas={"mse":score(),"plans":rank(task,m.action_encoder,predict)}
            if grounded or local:
                meas["active_per_batch"]=activation
            if conflict:
                meas["mean_local_separation"]=float(np.mean(conflict))
            if search:
                meas["radii"]=radii
            if data is not None:
                meas["branches"]=branch_test(data,m.action_encoder,predict)
            if targeted:
                meas["stress"]=stress()
            if segment=="segment-validation":
                meas["validation"]=branch_test(validation,m.action_encoder,predict)
            if segment in ("branch-anchor","prefix-anchor"):
                from branch_anchor import evaluate as anchor_evaluate
                meas["anchor"]=anchor_evaluate(m,task)
            if str(seed) in runs:
                for s in panels:
                    np.testing.assert_allclose(meas["mse"][s],runs[str(seed)]["mse"][s],atol=1e-6,rtol=1e-5)
            runs[str(seed)]=meas
            save()
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    if "--native-audit" in sys.argv:
        native_audit(sys.argv[1])
    else:
        run(sys.argv[1],"--branches" in sys.argv,"--grounded" in sys.argv,
            any(f in sys.argv for f in ("--local","--search","--target")),"--search" in sys.argv or "--target" in sys.argv,
            "--target" in sys.argv,"prefix-anchor" if "--prefix-anchor" in sys.argv else "branch-anchor" if "--anchor" in sys.argv else "segment-validation" if "--confirm" in sys.argv else "two-goals" if "--two-goals" in sys.argv else "segment" if "--segment" in sys.argv else False)
