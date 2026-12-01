"""Estimate an upstream error using an action-specific observation map calibrated on original training logs."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,panel,model_for
from motion_train import choose


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    train,raw=(torch.cat([p[i] for p in parts]) for i in (0,1))
    train_ids=np.concatenate([p[2] for p in parts])
    with np.load(HERE/f"choice-branches-{task}.npz") as f,np.load(HERE/f"motion-follow-{task}.npz") as after:
        np.testing.assert_array_equal(f["ids"],after["ids"])
        pre,x,prefix,act=[torch.from_numpy(f[k]) for k in ("pre","end","prefix","branches")]
        y,c=torch.from_numpy(after["end"]),torch.from_numpy(after["action"])
        dist0,dist1=f["dist"],after["dist"]
        ids=f["ids"].tolist()
    assert not set(ids)&set(train_ids)
    m=model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
    def predict(h,a):
        return torch.cat([m.predict(v,w)[:,-1] for v,w in zip(h.split(64),a.split(64))])
    ac=m.action_encoder(raw)
    source,terminal=[],[]
    for j in (2,3,4):
        source.append(train[:,j]-predict(train[:,j-2:j],ac[:,j-2:j]))
        terminal.append(train[:,j+1]-predict(train[:,j-2:j+1],ac[:,j-2:j+1]))
    source,terminal=torch.cat(source).double(),torch.cat(terminal).double()
    # Uncentered second moments keep persistent prediction offsets as candidate directions.
    _,s,v=torch.linalg.svd(source,full_matrices=False)
    rank=min(32,int(torch.searchsorted(s.square().cumsum(0)/s.square().sum(),.90))+1)
    basis=(v[:rank]*s[:rank,None]/len(source)**.5).float()
    cov=terminal.T@terminal/len(terminal)
    # OAS shrinkage for a stable full terminal noise metric, fitted on training episodes only.
    dim=cov.shape[0]
    mu=cov.trace()/dim
    avg=cov.square().mean()
    shrink=float(((avg+mu.square())/((len(terminal)+1)*(avg-mu.square()/dim)).clamp_min(1e-16)).clamp(0,1))
    noise=(1-shrink)*cov+shrink*mu*torch.eye(dim,dtype=cov.dtype)
    whitener=torch.linalg.cholesky(noise+torch.eye(dim,dtype=cov.dtype)*mu*1e-9)
    n,k=x.shape[:2]
    first=m.action_encoder(torch.cat([prefix[:,None].expand(n,k,2,-1),act[:,:,None]],2).flatten(0,1)).reshape(n,k,3,-1)
    nxt=m.action_encoder(torch.cat([prefix[:,None,-1:].expand(n,k,1,-1),act[:,:,None],c[:,None].expand(n,k,1,-1)],2).flatten(0,1))
    def fork(z):
        h=torch.cat([pre[:,:2],z[:,None]],1)[:,None].expand(n,k,3,-1).flatten(0,1)
        return predict(h,first.flatten(0,1)).reshape_as(x)
    def after_action(mid):
        h=torch.cat([pre[:,None,1:].expand(n,k,2,-1),mid[:,:,None]],2).flatten(0,1)
        return predict(h,nxt).reshape_as(y)
    def observe(z):
        return predict(torch.cat([pre[:,:2],z[:,None]],1),first[:,0])
    real=pre[:,2]
    imagined=predict(pre[:,:2],m.action_encoder(prefix))
    teacher=fork(real)
    def panel_scores(p,truth,distance):
        p,truth=p[:,1:].double(),truth[:,1:].double()
        err=p-truth
        center=lambda v:v-v.mean(1,keepdim=True)
        cost=(p[:,:,None]-truth[:,None]).square().mean(-1).numpy()
        got,best=choose(cost,distance[:,1:,1:],True)
        return dict(effect=center(err).square().sum((1,2)).tolist(),energy=center(truth).square().sum((1,2)).tolist(),
                    regret=(got-best).mean(1).tolist(),mse=err.square().mean((1,2)).tolist())
    pack={"ids":ids,"train":train_ids.tolist(),"rank":rank,"coverage":float(s[:rank].square().sum()/s.square().sum()),"shrink":shrink,"rows":{}}
    for start,z in (("imagined",imagined),("observed",real)):
        raw_p=fork(z)
        A=torch.stack([(observe(z+b)-observe(z-b))*.5 for b in basis],-1).double()
        # All action-specific linear measurements use the factual command exclusively.
        for source_type,anchor in (("data",x[:,0]),("model",teacher[:,0])):
            if start=="observed" and source_type=="model":
                continue
            r=(anchor-raw_p[:,0]).double().unsqueeze(2)
            def solve(matrix,target):
                normal=matrix.transpose(1,2)@matrix
                return torch.linalg.solve(normal+torch.eye(rank,dtype=normal.dtype),matrix.transpose(1,2)@target).squeeze(2)
            ws=torch.linalg.solve_triangular(whitener,A,upper=False)
            wy=torch.linalg.solve_triangular(whitener,r,upper=False)
            coefficients=solve(ws,wy)
            eye_dir=solve(A/mu.sqrt(),r/mu.sqrt())
            d=coefficients.float()@basis
            estimates={"linear_prior":d,"isotropic_noise":eye_dir.float()@basis,
                       "wrong_state":torch.nn.functional.normalize(d.roll(1,0),dim=1)*d.norm(dim=1,keepdim=True),
                       "zero":torch.zeros_like(z),"known_prefix":real-z}
            result={}
            for key,shift in estimates.items():
                changed=fork(z+shift)
                anchored=changed+(anchor[:,None]-changed[:,:1])
                torch.testing.assert_close(anchored[:,0],anchor,atol=2e-6,rtol=1e-4)
                result[key]={"fork":panel_scores(anchored,x,dist0),"common":panel_scores(after_action(anchored),y,dist1),
                             "direction":torch.nn.functional.cosine_similarity(shift,real-z).tolist(),
                             "factual":(changed[:,0]-anchor).square().mean(1).tolist()}
                if source_type=="model":
                    result[key]["model_target"]=panel_scores(anchored,teacher,dist0)["effect"]
            pack["rows"][start+"_"+source_type]=result
    (HERE/f"branch-posterior-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
