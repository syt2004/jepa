"""Train on the middle-state correction invisible to today's choice and visible one step later."""
import json
import sys
import numpy as np
import torch
from torch.nn.functional import normalize
from method_pilot import HERE, SEEDS
from trace_offset import assemble, evaluate, test_sets
from motion_train import choose


def directions(model,z,emb,other):
    n = len(z)
    # Two middle actions from the same factual prefix; the last action is shared.
    middle_actions = torch.stack([emb[:,:2],torch.stack([emb[:,0],other],1)],1).flatten(0,1)
    past = z[:,:2].repeat_interleave(2,0)
    with torch.no_grad():
        middle = model.predict(past,middle_actions)[:,-1]
    with torch.enable_grad():
        p = middle.detach().requires_grad_()
        ctx = torch.cat([past.detach(),p[:,None]],1)
        ac = torch.cat([middle_actions,emb[:,2:3].repeat_interleave(2,0)],1).detach()
        out = model.predict(ctx,ac)[:,-1]
        cost = (out-z[:,3].detach().repeat_interleave(2,0)).square().sum(1)/2
        left,right = cost.reshape(n,2).unbind(1)
        grad, = torch.autograd.grad((right-left).sum(),p)
        future = grad.reshape(n,2,-1).double().sum(1)
    middle = middle.reshape(n,2,-1).double()
    now = normalize(middle[:,1]-middle[:,0],dim=-1,eps=1e-14)
    normal = future-now*(future*now).sum(1,keepdim=True)
    return now,normalize(future,dim=-1,eps=1e-14),normalize(normal,dim=-1,eps=1e-14),normal.norm(dim=1)/future.norm(dim=1).clamp_min(1e-14)


def equal_budget(error,now,future):
    # The maximum-separation pair at half the removable normal error. If the
    # future gradient has no transverse component, use the same repair twice.
    e=error-now*(error*now).sum(1,keepdim=True)
    a=normalize(e,dim=1,eps=1e-15)
    normal=future-now*(future*now).sum(1,keepdim=True)
    t=normal-a*(normal*a).sum(1,keepdim=True)
    size=t.norm(dim=1,keepdim=True)
    offset=torch.where(size>1e-10,t/size.clamp_min(1e-15),torch.zeros_like(t))*e.norm(dim=1,keepdim=True)/2
    plus,minus=e/2+offset,e/2-offset
    torch.testing.assert_close(plus.norm(dim=1),minus.norm(dim=1),rtol=1e-8,atol=1e-10)
    torch.testing.assert_close((error-plus).norm(dim=1),(error-minus).norm(dim=1),rtol=1e-8,atol=1e-10)
    return plus,minus


def solve(H,E,F,R,axes,train,val):
    # Anchor all three factual one-step predictions and the ordinary three-step endpoint.
    X = torch.cat([H[train].flatten(0,1),F[train,-1]])
    Y = torch.cat([E[train].flatten(0,1),R[train,-1]])
    feat,target = H[train,1],E[train,1]
    gram = feat@X.T
    eig,U = torch.linalg.eigh(X@X.T)
    eye = torch.eye(len(train),dtype=X.dtype)
    scale = H[train].square().sum(-1).mean()
    choices = {}
    def select(key,weight):
        move = F[val,-1]@weight
        beta = ((move*R[val,-1]).sum()/move.square().sum().clamp_min(1e-16)).clamp(0,1)
        err = float((beta*move-R[val,-1]).square().mean())
        if key not in choices or err<choices[key][0]:
            choices[key] = (err,beta*weight)
    for lam in (.01,.1,1.,10.):
        penalty = lam*scale
        inv = (U/(eig.clamp_min(0)+penalty))@U.T
        base = X.T@(inv@Y)
        select("ordinary",base)
        prop = (feat.T-X.T@(inv@gram.T))/penalty
        kernel = feat@prop
        remain = target-feat@base
        select("repeat_middle",base+prop@torch.linalg.solve(kernel+eye,remain))
        for key,all_dirs in axes.items():
            v = all_dirs[train]
            dual = torch.linalg.solve(kernel*(v@v.T)+eye/target.shape[1],(v*remain).sum(1))
            w = base+prop@(v*dual[:,None])
            torch.testing.assert_close(target.shape[1]*((target-feat@w)*v).sum(1),dual,atol=1e-6,rtol=1e-5)
            select(key,w)
    updates = {k:v[1] for k,v in choices.items()}
    base,proposed = updates["ordinary"],updates["later_only"]
    updates["matched"] = base*(proposed.norm()/base.norm().clamp_min(1e-16))
    updates["small"] = proposed*(base.norm()/proposed.norm().clamp_min(1e-16))
    return updates


def follow(model,task,panel,confirm=False):
    ids,pre,prev,acts,_,_ = panel
    tag="motion-follow-confirm" if confirm else "aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{tag}-{task}.npz") as data:
        np.testing.assert_array_equal(data["ids"],ids)
        y=torch.from_numpy(data["end"]).double()
        final=torch.from_numpy(data["action"])
        dist=data["dist"]
    n,k=acts.shape[:2]
    history=pre[:,1:].repeat_interleave(k,0)
    action=torch.cat([prev[:,-1:].repeat_interleave(k,0),acts.reshape(n*k,1,-1),
                      final.repeat_interleave(k,0)],1)
    emb=model.action_encoder(action)
    p=model.predict(history,emb[:,:2])[:,-1:]
    ctx=torch.cat((history,p),1)
    forecast=model.predict(ctx,emb)[:,-1].reshape_as(y).double()
    gap=(forecast[:,:,None]-y[:,None]).square().mean(-1).numpy()
    chosen,best=choose(gap,dist,True)
    e=forecast-y
    centered=e-e.mean(1,keepdim=True)
    return {"regret":(chosen-best).mean(1).tolist(),"effect":centered.square().sum((1,2)).tolist()}


@torch.no_grad()
def run(task,confirm=False):
    model,z,u,ids,H,E,F,R = assemble(task)
    emb = model.action_encoder(u)
    zero = model.action_encoder(torch.zeros_like(u[:,1:2]))[:,0]
    now,future,v,fraction = directions(model,z,emb,zero)
    assert (now*v).sum(1).abs().max()<1e-7
    generator = torch.Generator().manual_seed(512302)
    random = torch.randn(v.shape,generator=generator,dtype=v.dtype)
    random = normalize(random-now*(random*now).sum(1,keepdim=True),dim=1)
    # Verify the finite score-gap invariance on the actual middle prediction, for a real goal.
    first = model.pred_proj.net[-1](H[:,1].float()).double()
    other = model.predict(z[:,:2],torch.stack((emb[:,0],zero),1))[:,-1].double()
    correct = v*(v*E[:,1]).sum(1,keepdim=True)
    def margin(shift):
        return (first+shift-z[:,3]).square().sum(1)-(other+shift-z[:,3]).square().sum(1)
    gap = margin(correct)-margin(0)
    # collect() and predict() can differ at float32 rounding precision.
    assert gap.abs().max()<.003
    layer = model.pred_proj.net[-1]
    initial = layer.weight.clone()
    groups = torch.arange(len(ids)*3).reshape(-1,3)
    tests = test_sets(task,set(ids))
    extra=None
    if confirm:
        with np.load(HERE/f"segment-validation-branches-{task}.npz") as q:
            extra=(q["ids"].tolist(),*(torch.from_numpy(q[k]) for k in ("pre","prefix","branches","end")),q["dist"])
        assert not set(extra[0]) & (set(ids)|set(tests["natural"][0]))
    result = {"ids":{k:v[0] for k,v in tests.items()},"ratio":fraction.tolist(),
              "max_current_gap_drift":float(gap.abs().max()),"splits":{}}
    for seed in SEEDS:
        split = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val = groups[split[:80]].flatten(),groups[split[80:]].flatten()
        swapped = v.clone()
        for group in (train,val):
            off = v[group].roll(3,0)
            swapped[group] = normalize(off-(off*now[group]).sum(1,keepdim=True)*now[group],dim=1)
        axes = {"later_only":v,"future":future,"current":now,"wrong":swapped,"random":random}
        axis=normalize(E[:,1]-now*(E[:,1]*now).sum(1,keepdim=True),dim=1,eps=1e-15)
        axes["mirror"]=2*axis*(axis*v).sum(1,keepdim=True)-v
        moves = solve(H,E,F,R,axes,train,val)
        row = {"fit":ids[split[:80]].tolist(),"cal":ids[split[80:]].tolist(),"arms":{}}
        for key,delta in moves.items():
            layer.weight.copy_(initial+delta.T.float())
            if confirm:
                row["arms"][key] = {"follow":follow(model,task,extra,True)}
            else:
                row["arms"][key] = evaluate(model,task,tests)
                row["arms"][key]["follow"] = follow(model,task,tests["natural"])
        layer.weight.copy_(initial)
        result["splits"][str(seed)] = row
    tag="confirm-" if confirm else ""
    if confirm:
        result["ids"]={"confirm":extra[0]}
    (HERE/f"postponed-choice-{tag}{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],"--confirm" in sys.argv[2:])
