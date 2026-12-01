"""Evaluate the same parameter update with and without averaging over start states first."""
import json
import sys
import numpy as np
import torch
from action_moment import collect,remove_history,ridge,whiten
from contrast_interval import build
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from motion_train import measure


def center(x):
    return x-x.mean(1,keepdim=True)


def stats(a,b):
    return float((a*b).sum()/a.square().sum().clamp_min(1e-20))


@torch.no_grad()
def alternative(model,h,raw_prefix,commands):
    n,k=commands.shape[:2]
    u=torch.cat([raw_prefix[:,None].expand(-1,k,-1,-1),commands[:,:,None]],2)
    return collect(model,h.repeat_interleave(k,0),model.action_encoder(u.flatten(0,1))).reshape(n,k,-1)


@torch.no_grad()
def run(task,bridge=False,aligned=False):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,raw=(torch.cat([a[k] for a in parts]) for k in (0,1))
    ids=np.concatenate([a[2] for a in parts])
    test=panel(task,HERE/f"fresh-{task}.npz")
    model=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    original=head.weight.clone()
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    tr=build(model,x[:,:3],u,x[:,3])
    history=torch.cat([tr["x"],u[:,:2].flatten(1)],1).double()
    arrays=torch.cat([tr["raw"],tr["feat"],tr["r"]],1)
    src="aligned-actions" if aligned else "shared-actions"
    with np.load(HERE/f"{src}-primary-{task}.npz") as b:
        shared=dict(b)
    nat_src="aligned-natural" if aligned else "choice-branches"
    with np.load(HERE/f"{nat_src}-{task}.npz") as b:
        native=dict(b)
    assert np.array_equal(shared["ids"],test[2]) and not set(ids)&set(test[2])
    assert np.array_equal(shared["branches"][:,1:],np.broadcast_to(shared["branches"][:1,1:],shared["branches"][:,1:].shape))
    bank=torch.from_numpy(shared["branches"][0,1:])
    tr_alt=alternative(model,tr["h"],u[:,:2],bank[None].expand(len(u),-1,-1))
    pre,prev,act,y=[torch.from_numpy(shared[k]) for k in ("pre","prefix","branches","end")]
    d=build(model,pre,torch.cat([prev,act[:,:1]],1),y[:,0])
    af=alternative(model,d["h"],prev,act)
    res=y.double()-head(af.float()).double()
    raw_action=tr["raw"]
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    old=json.loads((HERE/f"action-moment-{task}.json").read_bytes())
    resbank=center(res[:,1:])
    pred_rows=af[:,1:]-af[:,1:].mean(1,keepdim=True)
    natural_a=torch.from_numpy(native["branches"])
    natural_f=alternative(model,d["h"],prev,natural_a)
    natural_r=center(torch.from_numpy(native["end"]).double()-head(natural_f.float()).double())
    # At fixed starts one can replay a policy-independent assignment from the same action menu.
    rand=torch.Generator().manual_seed(390121)
    assign=torch.randint(len(bank),(2000,len(pre)),generator=rand)
    idx=torch.arange(len(pre))
    out={"ids":test[2].tolist(),"bank":shared["bank"].tolist(),"splits":{}}
    if bridge:
        archive,controls,_=test
        torch.testing.assert_close(controls[:,:3],torch.cat([prev,act[:,:1]],1))
        other=build(model,archive[:,:3],controls[:,:3],archive[:,3])
        archive_features=alternative(model,other["h"],prev,act)
        extra={"archive":(archive_features,archive[:,3]),"replay":(af,y[:,0])}
        out["paired_inputs"]={"mse":(archive[:,:3]-pre).square().mean((0,2)).tolist(),
             "target_mse":float((archive[:,3]-y[:,0]).square().mean()),
             "motion":float((archive[:,1:4]-archive[:,:3]).square().mean())}
    for seed in SEEDS:
        p=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,val=groups[p[:80]].flatten(),groups[p[80:]].flatten()
        clean=remove_history(history,arrays,fit,val)
        q,f,r=clean.split([raw_action.shape[1],tr["feat"].shape[1],tr["r"].shape[1]],1)
        w=whiten(q[fit])
        q=q@w
        moment=lambda a,b:a.T@b/len(a)
        update=ridge(moment(q[fit],f[fit]),moment(q[fit],r[fit]))
        logstep=stats(moment(q[val],f[val])@update,moment(q[val],r[val]))
        assert abs(logstep-old["splits"][str(seed)]["arms"]["moment"]["log_alpha"])<1e-4
        # Each history observes one actual label. The reference action mean uses predictions alone.
        def single(factual,alt,err):
            direction=(factual-alt.mean(1))@update
            energy=(center(alt)@update).square().sum((1,2)).sum()/alt.shape[1]
            return float((direction*err).sum()/energy.clamp_min(1e-20))
        own=single(tr["feat"][val],tr_alt[val],tr["r"][val])
        # Predict history-common residual without using the candidate action in the conditional mean.
        own_center=single(tr["feat"][val],tr_alt[val],r[val])
        if bridge:
            modes={}
            for hname,(features,_) in extra.items():
                for yname,(_,target) in extra.items():
                    err=target.double()-head(features[:,0].float()).double()
                    v=(features[:,0]-features[:,1:].mean(1))@update
                    energy=(center(features[:,1:])@update).square().sum((1,2))/len(bank)
                    modes[hname+"_"+yname]={"dot":(v*err).sum(1).tolist(),"den":energy.tolist()}
            by_offset=[]
            for sub in val.reshape(-1,3).T:
                by_offset.append(single(tr["feat"][sub],tr_alt[sub],tr["r"][sub]))
            out["splits"][str(seed)]={"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),
                                      "offsets":by_offset,"modes":modes}
            continue
        movement=pred_rows@update
        denom=movement.square().sum((1,2))
        dot=(movement*resbank).sum((1,2))
        pooled=stats(movement.mean(0),resbank.mean(0))
        total=stats(movement,resbank)
        natural_m=center(natural_f)@update
        natural_best=stats(natural_m,natural_r)
        if not aligned:
            old_test=old["splits"][str(seed)]["arms"]["moment"]["tests"]["primary"]
            np.testing.assert_allclose(natural_best,sum(old_test["dot"])/sum(old_test["movement"]),atol=2e-4)
        common=(movement.mean(0)*resbank.mean(0)).sum()*len(pre)
        varying=((movement-movement.mean(0))*(resbank-resbank.mean(0))).sum()
        torch.testing.assert_close(common+varying,dot.sum())
        actual=single(af[:,0],af[:,1:],res[:,0])
        def sample_outcome(err):
            per=(movement*err).sum(2)
            sample=per[idx,assign].sum(1)*len(bank)/denom.sum().clamp_min(1e-20)
            return [float(v) for v in sample.quantile(torch.tensor([.025,.5,.975],dtype=sample.dtype))]
        observed=sample_outcome(res[:,1:])
        # Using true mean residual only as a reference for the variance attainable with an oracle.
        oracle=sample_outcome(resbank)
        row={"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),
             "steps":{"log":logstep,"single":own,"centered":own_center,"same_starts_factual":actual,
                      "pooled_menu":pooled,"actual_menu":total,"actual_natural":natural_best},
             "powers":{"dot":dot.tolist(),"den":denom.tolist(),"common":float(common),"varying":float(varying)},
             "randomized":observed,"oracle_randomized":oracle,"arms":{}}
        for k,alpha in (("none",0),("log",logstep),("single",own),("centered",own_center)):
            # The identical symmetric range lets either source select the opposite update if warranted.
            alpha=float(np.clip(alpha,-1,1))
            head.weight.copy_(original+alpha*update.T.float())
            row["arms"][k]={"step":alpha,"natural":measure(model,native,test,task),"shared":measure(model,shared,test,task)}
        head.weight.copy_(original)
        out["splits"][str(seed)]=row
    prefix="response-source" if bridge else "balanced-response"
    if aligned:
        prefix+="-aligned"
    (HERE/f"{prefix}-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],"--bridge" in sys.argv,"--aligned" in sys.argv)
