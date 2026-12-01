"""Apply locked log-fitted updates on both archive-matched Reacher fork cohorts."""
import json
import numpy as np
import torch
from action_moment import collect,remove_history,ridge,whiten
from balanced_response import center,alternative,stats
from contrast_interval import build
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from motion_train import choose


@torch.no_grad()
def run():
    task="reacher"
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,raw=(torch.cat([a[k] for a in parts]) for k in (0,1))
    ids=np.concatenate([a[2] for a in parts])
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    model=model_for(task,2).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    init=head.weight.clone()
    d=build(model,x[:,:3],u,x[:,3])
    history=torch.cat([d["x"],u[:,:2].flatten(1)],1).double()
    arrays=torch.cat([d["raw"],d["feat"],d["r"]],1)
    data={}
    out={"ids":{},"splits":{}}
    with np.load(HERE/"reacher-appearance-field.npz") as f:
        forbidden=set(f["fit"])|set(ids)
    for tag in ("primary","external","natural"):
        name="aligned-natural-reacher" if tag=="natural" else f"aligned-actions-{tag}-reacher"
        with np.load(HERE/(name+".npz")) as b:
            keep=~np.isin(b["ids"],list(forbidden))
            start,prev,y,act=[torch.from_numpy(b[k][keep]) for k in ("pre","prefix","end","branches")]
            distance=b["dist"][keep]
            out["ids"][tag]=b["ids"][keep].tolist()
        if tag=="primary":
            bank=act[0,1:].clone()
        if tag!="natural":
            act,y,distance=act[:,1:],y[:,1:],distance[:,1:,1:]
            torch.testing.assert_close(act,bank[None].expand_as(act))
        data[tag]=(start,prev,y,act,distance)
    assert not set(out["ids"]["primary"])&set(out["ids"]["external"])
    tr_alt=alternative(model,d["h"],u[:,:2],bank[None].expand(len(u),-1,-1))
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    def score():
        results={}
        for tag,(start,prev,y,act,distance) in data.items():
            mid=model.predict(start[:,:2],model.action_encoder(prev))[:,-1:]
            h=torch.cat([start[:,:2],mid],1)
            features=alternative(model,h,prev,act)
            pred=head(features.float()).double()
            err=pred-y.double()
            cost=(pred[:,:,None]-y[:,None]).square().mean(-1).numpy()
            got,best=choose(cost,distance,True)
            results[tag]={"effect":center(err).square().sum((1,2)).tolist(),"regret":(got-best).mean(1).tolist()}
        return results
    out["base"]=score()
    prior=json.loads((HERE/"balanced-response-aligned-reacher.json").read_bytes())
    for seed in SEEDS:
        p=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,val=groups[p[:80]].flatten(),groups[p[80:]].flatten()
        clean=remove_history(history,arrays,fit,val)
        q,f,r=clean.split([d["raw"].shape[1],d["feat"].shape[1],d["r"].shape[1]],1)
        q=q@whiten(q[fit])
        m=lambda a,b:a.T@b/len(a)
        update=ridge(m(q[fit],f[fit]),m(q[fit],r[fit]))
        v=(d["feat"][val]-tr_alt[val].mean(1))@update
        power=(center(tr_alt[val])@update).square().sum()/len(bank)
        single=float((v*d["r"][val]).sum()/power)
        old=prior["splits"][str(seed)]
        np.testing.assert_allclose(single,old["steps"]["single"],atol=1e-5)
        candidate=float(np.clip(single,-1,1))*update
        factual=ridge(d["feat"][fit],d["r"][fit])
        scale=np.clip(stats(d["feat"][val]@factual,d["r"][val]),0,1)
        factual*=scale
        corrected=ridge(f[fit],r[fit])
        cscale=np.clip(stats(m(q[val],f[val])@corrected,m(q[val],r[val])),0,1)
        corrected*=cscale
        cases={"single":candidate,"old":old["arms"]["log"]["step"]*update,"factual":factual,
               "factual_matched":factual*(candidate.norm()/factual.norm().clamp_min(1e-15)),"conditional":corrected}
        record={"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),"arms":{}}
        for key,delta in cases.items():
            head.weight.copy_(init+delta.T.float())
            record["arms"][key]=score()
        head.weight.copy_(init)
        out["splits"][str(seed)]=record
    (HERE/"appearance-confirmation-reacher.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run()
