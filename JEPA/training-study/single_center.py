"""Learn a candidate menu's center from a single observed endpoint and unlabeled sibling plans."""
import json
import sys
import zipfile
import numpy as np
import torch
from choice_pixels import images
from fork_switch_fit import rollout
from method_pilot import HERE,SEEDS,model_for
from menu_projection import projected_center
from goal_coordinates import goal_coordinate_scores
from witness_switch import pair_metrics


@torch.no_grad()
def data(m,new=False):
    if new:
        path=HERE/"logged-forks-raw-pusht.npz"
        start,end=[],[]
        with zipfile.ZipFile(path) as archive,archive.open("frames.npy") as stream:
            version=np.lib.format.read_magic(stream)
            assert version==(1,0)
            shape,fort,dtype=np.lib.format.read_array_header_1_0(stream)
            assert not fort and dtype==np.uint8
            size=int(np.prod(shape[1:]))
            for i in range(shape[0]):
                block=stream.read(size)
                if i<80:
                    continue
                raw=np.frombuffer(block,dtype=dtype).reshape(shape[1:])
                z=m.encode({"pixels":images(torch.from_numpy(raw[:,[0,-1]].copy()))})["emb"]
                start.append(z[:,0])
                end.append(z[:,1])
        z,y=map(torch.stack,(start,end))
        with np.load(path) as f:
            ids,dist,u=f["groups"][80:],f["dist"][80:],torch.from_numpy(f["actions"][80:])
    else:
        with np.load(HERE/"logged-forks-pusht.npz") as f:
            z,y,u=[torch.from_numpy(f[k]) for k in ("start","end","actions")]
            ids,dist=f["groups"],f["dist"]
    z=z[:,:1].expand_as(z)
    feat,p=rollout(m,z,u)
    return ids,dist,z.double(),y.double(),u.flatten(2).double(),feat.double(),p.double()


def regression(x,target,tr,cal,cal_target,apply):
    mu=x[tr].mean(0)
    mu_y=target[tr].mean(0)
    a=x[tr]-mu
    U,s,V=torch.linalg.svd(a,full_matrices=False)
    rhs=U.T@(target[tr]-mu_y)
    best=None
    for lam in (.001,.01,.1,1.,10.):
        w=V.T@((s/(s.square()+lam*s.square().mean().clamp_min(1e-15)))[:,None]*rhs)
        v=(x[cal]-mu)@w+mu_y
        scale=((v*cal_target).sum()/v.square().sum().clamp_min(1e-15)).clamp(0,1)
        loss=float((scale*v-cal_target).square().mean())
        if best is None or loss<best[0]:
            best=loss,w,scale
    return [best[2]*((q-mu)@best[1]+mu_y) for q in apply]


def kernel_regression(x,target,tr,cal,cal_target,apply):
    train=x[tr]
    d=torch.cdist(train,train).square()
    radius=d.triu(1)[d.triu(1)>0].median()
    prior=target[tr].mean(0)
    calibration=torch.cdist(x[cal],train).square()
    best=None
    for width in (.125,.5,2.,8.):
        bandwidth=radius*width
        kernel=torch.exp(-d/bandwidth)
        eigen,basis=torch.linalg.eigh(kernel)
        rhs=basis.T@(target[tr]-prior)
        for ridge in (.01,.1,1.):
            coef=basis@(rhs/(eigen.clamp_min(0)+ridge)[:,None])
            pred=torch.exp(-calibration/bandwidth)@coef+prior
            scale=((pred*cal_target).sum()/pred.square().sum().clamp_min(1e-15)).clamp(0,1)
            loss=float((scale*pred-cal_target).square().mean())
            if best is None or loss<best[0]:
                best=loss,coef,bandwidth,scale
    _,coef,bandwidth,scale=best
    return [scale*(torch.exp(-torch.cdist(q,train).square()/bandwidth)@coef+prior) for q in apply]


@torch.no_grad()
def run():
    m=model_for("pusht",2).eval().requires_grad_(False)
    original=data(m)
    new=data(m,True)
    ids,dist,start,y,actions,F,p=original
    perm=np.random.default_rng(2112701).permutation(len(ids))
    tr,cal,ev=perm[85:],perm[60:85],perm[:60]
    assert set(new[0]).issubset(ids[ev]) and not set(new[0])&set(ids[tr])
    def features(values,ref):
        def norm(x,r):
            a=r[tr].flatten(0,1)
            return (x-a.mean(0))/a.std(0).clamp_min(1e-5)/a.shape[-1]**.5
        return torch.cat([norm(v,r) for v,r in zip(values,ref)],-1)
    base=[start,actions,F]
    x=features(base,base)
    new_x=features([new[2],new[4],new[5]],base)
    testsets=[("original",x[ev],y[ev],p[ev],dist[ev]),("new_plans",new_x,new[3],new[-1],new[1])]
    ix=torch.arange(len(ids))
    residual=y-p
    ebar=residual.mean(1)
    def energy(v):
        return (v-v.mean(1,keepdim=True)).square().mean((1,2))
    out={"train":ids[tr].tolist(),"cal":ids[cal].tolist(),"ids":{"original":ids[ev].tolist(),"new_plans":new[0].tolist()},
         "variance":{},"splits":{}}
    for name,_,yt,pt,_ in testsets:
        out["variance"][name]={"raw":energy(yt).tolist(),"corrected":energy(yt-pt).tolist(),
                               "wrong":energy(yt-pt.roll(1,1)).tolist()}
        torch.testing.assert_close((yt-pt+pt.mean(1,keepdim=True)).mean(1),yt.mean(1))
    for seed in SEEDS:
        generator=torch.Generator().manual_seed(seed)
        arm=torch.randint(p.shape[1],(len(ids),),generator=generator)
        yp=y[ix,arm]
        pp=p[ix,arm]
        observed=yp-pp
        raw=yp-p.mean(1)
        wrong=yp-p[ix,(arm+1)%p.shape[1]]
        assert not set(ids[ev])&set(ids[np.r_[tr,cal]])
        shifts={}
        for mode,target in (("single",observed),("raw",raw),("wrong",wrong),("all_labels",ebar)):
            # Same single observed calibration outcome for every deployable arm.
            shifts[mode]=regression(x.mean(1),target,tr,cal,observed[cal] if mode!="all_labels" else ebar[cal],
                                     [v[1].mean(1) for v in testsets])
        for mode in ("projected","shuffled_directions"):
            shifts[mode]=projected_center(x.mean(1),p,observed,tr,cal,[v[1].mean(1) for v in testsets],
                                          shuffled=mode=="shuffled_directions")
        shifts["kernel_single"]=kernel_regression(x.mean(1),observed,tr,cal,observed[cal],[v[1].mean(1) for v in testsets])
        shifts["kernel_all_labels"]=kernel_regression(x.mean(1),ebar,tr,cal,ebar[cal],[v[1].mean(1) for v in testsets])
        kernel_individual=kernel_regression(x[ix,arm],observed,tr,cal,observed[cal],[v[1] for v in testsets])
        # Ordinary action-dependent correction uses exactly the same labels and features.
        individual=regression(x[ix,arm],observed,tr,cal,observed[cal],[v[1] for v in testsets])
        row={"fit_labeled_plan":arm[tr].tolist(),"cal_labeled_plan":arm[cal].tolist(),"arms":{}}
        ground=goal_coordinate_scores(start[:,0],yp,pp,tr,cal,[
            ("original",start[ev,0],y[ev],p[ev],dist[ev]),("new_plans",new[2][:,0],new[3],new[-1],new[1])],regression)
        for name,methods in ground.items():
            for k,stats in methods.items():
                row["arms"].setdefault(k,{})[name]=stats
        for no,(name,_,yt,pt,ds) in enumerate(testsets):
            zero=torch.zeros_like(pt[:,:1])
            options={k:v[no][:,None] for k,v in shifts.items()}
            options.update(native=zero,ordinary=individual[no],average_ordinary=individual[no].mean(1,keepdim=True),
                           kernel_ordinary=kernel_individual[no],kernel_average=kernel_individual[no].mean(1,keepdim=True),
                           oracle=(yt-pt).mean(1,keepdim=True))
            for k,v in options.items():
                c=(pt[:,:,None]+v[:,:,None]-yt[:,None]).square().mean(-1)
                rec=pair_metrics(c.numpy(),ds)
                rec["center_mse"]=((pt+v).mean(1)-yt.mean(1)).square().mean(1).tolist()
                row["arms"].setdefault(k,{})[name]=rec
        out["splits"][str(seed)]=row
    (HERE/"single-center-pusht.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
