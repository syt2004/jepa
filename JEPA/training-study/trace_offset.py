"""Profile one common rollout error per clip and audit action choices on physical forks."""
import json
import sys
import numpy as np
import torch
from action_moment import collect
from balanced_response import alternative, center
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from motion_train import choose
from transition_plans import rank


def assemble(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,raw=(torch.cat([v[k] for v in parts]) for k in (0,1))
    ids=np.concatenate([v[2] for v in parts])
    m=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    a=m.action_encoder(u)
    rollout=x[:,:1]
    teacher,imagined=[],[]
    for j in range(3):
        teacher.append(collect(m,x[:,:j+1],a[:,:j+1]))
        feat=collect(m,rollout,a[:,:j+1])
        imagined.append(feat)
        rollout=torch.cat([rollout,m.pred_proj.net[-1](feat.float())[:,None]],1)
    H,F=torch.stack(teacher,1),torch.stack(imagined,1)
    head=m.pred_proj.net[-1]
    E=x[:,1:].double()-head(H.float()).double()
    R=x[:,1:].double()-head(F.float()).double()
    torch.testing.assert_close(R[:,0],E[:,0])
    return m,x,u,ids,H,E,F,R


def transform(x,kind):
    if kind=="trace":
        return center(x)
    if kind=="shuffle":
        mixed=torch.stack([x[:,j].roll(3*j,0) for j in range(x.shape[1])],1)
        return center(mixed)
    if kind=="first":
        return x-x[:,:1]
    if kind=="ordinary":
        return x
    raise ValueError(kind)


def fit(kind,H,E,F,R,fit,val):
    # Equal numbers of teacher-forced and generated tokens in every arm.
    X=torch.cat([H[fit],transform(F[fit],kind)],1).flatten(0,1)
    Y=torch.cat([E[fit],transform(R[fit],kind)],1).flatten(0,1)
    # Dual solve; the scaling of the ridge penalty comes from the same ordinary design.
    gram=X@X.T
    vals,vec=torch.linalg.eigh(gram)
    vals=vals.clamp_min(0)
    scale=H[fit].square().sum(-1).mean()
    left=X.T@vec
    right=vec.T@Y
    # Equal calibration: minimize actual frozen rollout error, including the option of no update.
    options=[]
    cross=F[val]@left
    for lam in (.01,.1,1.,10.):
        coef=right/(vals[:,None]+lam*scale)
        move=cross@coef
        alpha=((move*R[val]).sum()/move.square().sum().clamp_min(1e-20)).clamp(0,1)
        options.append((float((move*alpha-R[val]).square().mean()),lam,float(alpha)))
    _,lam,alpha=min(options)
    return alpha*left@(right/(vals[:,None]+lam*scale)),[lam,alpha]


def test_sets(task,exclude):
    sources={"natural":"aligned-natural" if task=="reacher" else "choice-branches",
             "shared":"aligned-actions-primary" if task=="reacher" else "shared-actions-primary"}
    if task=="reacher":
        sources["external"]="aligned-actions-external"
        with np.load(HERE/"reacher-appearance-field.npz") as f:
            exclude=exclude|set(f["fit"])
    if task=="tworooms":
        sources["external"]="segment-validation-branches"
    sets={}
    for tag,src in sources.items():
        with np.load(HERE/f"{src}-{task}.npz") as f:
            keep=~np.isin(f["ids"],list(exclude))
            assert keep.all() or (task=="reacher" and tag=="external")
            pre,prev,act,end=[torch.from_numpy(f[k][keep]) for k in ("pre","prefix","branches","end")]
            dist=f["dist"][keep]
            if tag=="shared" or (task=="reacher" and tag=="external"):
                act,end,dist=act[:,1:],end[:,1:],dist[:,1:,1:]
            sets[tag]=(f["ids"][keep].tolist(),pre,prev,act,end,dist)
    if "external" in sets:
        assert not set(sets["natural"][0])&set(sets["external"][0])
    return sets


def evaluate(model,task,sets):
    out={}
    for tag,(_,pre,prev,act,end,dist) in sets.items():
        mid=model.predict(pre[:,:2],model.action_encoder(prev))[:,-1:]
        h=torch.cat([pre[:,:2],mid],1)
        feats=alternative(model,h,prev,act)
        pred=model.pred_proj.net[-1](feats.float()).double()
        e=pred-end.double()
        cost=(pred[:,:,None]-end[:,None]).square().mean(-1).numpy()
        got,best=choose(cost,dist,True)
        out[tag]={"effect":center(e).square().sum((1,2)).tolist(),"regret":(got-best).mean(1).tolist(),
                  "mse":e.square().mean((1,2)).tolist()}
    plans=rank(task,model.action_encoder,model.predict)
    phys=json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
    assert plans["groups"]==phys["groups"]
    out["plan"]={k:choose(plans["cost"],np.asarray(phys[k]))[0].tolist() for k in ("error","success")}
    return out


@torch.no_grad()
def run(task):
    model,_,_,ids,H,E,F,R=assemble(task)
    head=model.pred_proj.net[-1]
    orig=head.weight.clone()
    sets=test_sets(task,set(ids))
    out={"ids":{k:v[0] for k,v in sets.items()},"base":evaluate(model,task,sets),"splits":{}}
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in SEEDS:
        p=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit_idx,val=groups[p[:80]].flatten(),groups[p[80:]].flatten()
        row={"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),"arms":{},"selection":{}}
        updates={}
        for k in ("ordinary","trace","shuffle","first"):
            delta,choice=fit(k,H,E,F,R,fit_idx,val)
            updates[k]=delta
            row["selection"][k]=choice
        updates["matched"]=updates["ordinary"]*updates["trace"].norm()/updates["ordinary"].norm().clamp_min(1e-20)
        for k,delta in updates.items():
            head.weight.copy_(orig+delta.T.float())
            row["arms"][k]=evaluate(model,task,sets)
        head.weight.copy_(orig)
        out["splits"][str(seed)]=row
    (HERE/f"trace-offset-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
