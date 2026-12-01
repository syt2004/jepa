"""Train a factual correction, then test which component transfers across action plans."""
import json
import sys
from itertools import combinations
import numpy as np
import torch
from anchored_radius import branch,compute
from fork_switch_fit import rollout,measures
from method_pilot import HERE,SEEDS,model_for
from trace_offset import assemble,test_sets
from witness_switch import pair_metrics


def disjoint(p,y,dist):
    n,k=p.shape[:2]
    ijgh=np.array([(i,j,g,h) for i,j in combinations(range(k),2)
                   for g,h in combinations([a for a in range(k) if a not in (i,j)],2)]).T
    i,j,g,h=ijgh
    full=(y-p).mean(1,keepdim=True)
    e=y-p
    leave=(e.sum(1,keepdim=True)-sum(e[:,v] for v in ijgh))/(k-4)
    gap=lambda goal:((p[:,j]-y[:,goal]).square()-(p[:,i]-y[:,goal]).square()).mean(-1)
    gi,gj=gap(g),gap(h)
    d=p[:,j]-p[:,i]
    pg,ph=dist[:,j,g]-dist[:,i,g],dist[:,j,h]-dist[:,i,h]
    ok=(pg*ph<0)&(np.minimum(abs(pg),abs(ph))>.01)
    out={"trials":ok.sum(1).tolist()}
    for name,offset in (("base",torch.zeros_like(full)),("same_menu",full),("disjoint",leave),("wrong_start",leave.roll(1,0))):
        add=2*(d*offset).mean(-1)
        score=((1+np.sign(pg)*np.sign((gi+add).numpy()))*(1+np.sign(ph)*np.sign((gj+add).numpy()))/4)
        out[name]=(score*ok).sum(1).tolist()
    return out


def fit(x,e,tr,cal,other,group=False):
    # Regularization and scaling use native outcomes only, without physical test labels.
    if group:
        xx,yy=x[tr].mean(1),e[tr].mean(1)
        xc,yc=x[cal].mean(1),e[cal].mean(1)
    else:
        xx,yy=x[tr].flatten(0,1),e[tr].flatten(0,1)
        xc,yc=x[cal].flatten(0,1),e[cal].flatten(0,1)
    mu,avg=xx.mean(0),yy.mean(0)
    u,s,v=torch.linalg.svd(xx-mu,full_matrices=False)
    target=u.T@(yy-avg)
    best=None
    for reg in (.0001,.001,.01,.1,1.,10.):
        w=v.T@((s/(s.square()+reg*s.square().mean().clamp_min(1e-15)))[:,None]*target)
        move=(xc-mu)@w+avg
        step=((move*yc).sum()/move.square().sum().clamp_min(1e-15)).clamp(0,1)
        val=float((step*move-yc).square().mean())
        if best is None or val<best[0]:
            best=(val,w,step)
    return [best[2]*((q-mu)@best[1]+avg) for q in other]


def features(train,panels,idx):
    def encode(q):
        parts=[]
        for x,raw in zip(q,train):
            ref=raw[idx].flatten(0,1)
            parts.append((x-ref.mean(0))/ref.std(0).clamp_min(1e-5)/ref.shape[-1]**.5)
        return torch.cat(parts,-1)
    return encode(train),[encode(q) for q in panels]


@torch.no_grad()
def run(task):
    if task=="logged":
        with np.load(HERE/"logged-forks-pusht.npz") as f:
            ids=f["groups"]
            z,y,a=[torch.from_numpy(f[k]) for k in ("start","end","actions")]
            dist=f["dist"]
        m=model_for("pusht",2).eval()
        z=z[:,:1].expand_as(z).contiguous()
        F,p=rollout(m,z,a)
        p,y=p.double(),y.double()
        x=[z.double(),F.double(),a.flatten(2).double()]
        rng=np.random.default_rng(2112701).permutation(len(ids))
        tr,cal,ev=rng[85:],rng[60:85],rng[:60]
        tests={"logged":(ids[ev],[v[ev] for v in x],p[ev],y[ev],dist[ev])}
        splits=[(0,tr,cal)]
        error=y-p
    else:
        m,z,a,ids,*_=assemble(task)
        F,p,_=compute(m,z[:,:2],m.action_encoder(a))
        y=z[:,3].double()
        group=lambda v:v.reshape(len(ids),3,-1).double()
        x=[group(z[:,1]),group(F),group(a.flatten(1))]
        error=group(y-p)
        sets=test_sets(task,set(ids))
        menus={"follow":sets["natural"],**{"fork_"+k:v for k,v in sets.items()}}
        if task=="cube":
            with np.load(HERE/"segment-validation-branches-cube.npz") as f:
                menus["confirmation"]=(f["ids"].tolist(),*(torch.from_numpy(f[k]) for k in ("pre","prefix","branches","end")),f["dist"])
        tests={}
        for name,panel in menus.items():
            immediate=name.startswith("fork_")
            f,_,_,dist,_,p,y,origin=branch(m,task,panel,name=="confirmation",immediate)
            sub,_,prev,act,_,_=panel
            n,k=p.shape[:2]
            if immediate:
                cmd=torch.cat((prev[:,None].expand(n,k,2,-1),act[:,:,None]),2)
            else:
                tag="motion-follow-confirm" if name=="confirmation" else "aligned-follow" if task=="reacher" else "motion-follow"
                with np.load(HERE/f"{tag}-{task}.npz") as d:
                    last=torch.from_numpy(d["action"])
                cmd=torch.cat((prev[:,None,-1:].expand(n,k,1,-1),act[:,:,None],last[:,None].expand(n,k,1,-1)),2)
            tests[name]=(np.asarray(sub),[origin,f.reshape(n,k,-1),cmd.flatten(2).double()],p,y,dist)
        splits=[]
        for seed in SEEDS:
            order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed)).numpy()
            splits.append((seed,order[:80],order[80:]))
    out={"ids":{k:v[0].tolist() for k,v in tests.items()},"oracle":{k:disjoint(v[2],v[3],v[4]) for k,v in tests.items()},"splits":{}}
    for seed,tr,cal in splits:
        xx,panels=features(x,[v[1] for v in tests.values()],tr)
        full=fit(xx,error,tr,cal,panels)
        # Only true repeated reset origins constitute training menus. The three
        # overlapping, different-start windows of other tasks are not siblings.
        trained=fit(xx,error,tr,cal,panels,True) if task=="logged" else None
        row={"fit":ids[tr].tolist(),"cal":ids[cal].tolist(),"arms":{}}
        for no,(name,(_,inputs,p,y,dist)) in enumerate(tests.items()):
            delta=full[no]
            center=delta.mean(1,keepdim=True)
            options={"native":p,"full":p+delta,"center":p+center,"difference":p+delta-center,
                     "wrong_start":p+center.roll(1,0),"global":p+error[tr].mean((0,1)),
                     "stay":p-p.mean(1,keepdim=True)+inputs[0][:,:1]}
            if trained is not None:
                options["group_fit"]=p+trained[no].mean(1,keepdim=True)
            for arm,q in options.items():
                c=(q[:,:,None]-y[:,None]).square().mean(-1)
                row["arms"].setdefault(arm,{})[name]=pair_metrics(c.numpy(),dist)
        out["splits"][str(seed)]=row
    (HERE/f"menu-center-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
