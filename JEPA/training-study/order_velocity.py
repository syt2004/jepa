"""Test whether the Reacher midpoint residual carries joint velocity and whether that explains order errors."""
import json
import numpy as np
import torch
from method_pilot import HERE,ROOT,model_for
from physics import environment
from useful_residual import systems


def ridge(x,y,lam):
    mu,offset=x.mean(0),y.mean(0)
    xx=x-mu
    gram=xx@xx.T
    scale=gram.diagonal().median().clamp_min(1e-12)
    w=xx.T@torch.linalg.solve(gram+lam*scale*torch.eye(len(gram),dtype=x.dtype),y-offset)
    return w,offset-mu@w


def standard(x):
    return x.square().mean().sqrt().clamp_min(1e-8)


@torch.no_grad()
def main():
    x,a,ids,m=systems("reacher")
    trainpos,vel=[],[]
    start=0
    for folder in ("prospective","timing","replication"):
        with np.load(ROOT/folder/"reacher"/"observations.npz") as f:
            n=len(f["eps"])
            if len(f["qvel"])==8*n:
                trainpos.extend(range(start,start+n))
                vel.append(f["qvel"][2*n:].reshape(n,6,2)[:,2:5])
        start+=n
    rows=(np.array(trainpos)[:,None]*3+np.arange(3)).flatten()
    x,a=x[rows],a[rows]
    truth=torch.from_numpy(np.concatenate(vel).reshape(-1,2)).double()
    z=x[:,2].double()
    p=m.predict(x[:,:2],a[:,:2])[:,-1].double()
    e=p-z
    history=x[:,:2].flatten(1).double()
    histact=a[:,:2].flatten(1).double()
    def features(z,e,h,ac):
        return {"image":z,"image_error":torch.cat([z,e*scales[0]],1),
                "history_action":torch.cat([z,h*scales[1],ac*scales[2]],1),
                "history_action_error":torch.cat([z,h*scales[1],ac*scales[2],e*scales[0]],1)}
    scales=[standard(z)/standard(q) for q in (e,history,histact)]
    inputs=features(z,e,history,histact)
    groups=np.random.default_rng(24037).permutation(len(trainpos))
    tr,va=[(g[:,None]*3+np.arange(3)).flatten() for g in (groups[16:],groups[:16])]
    decoders={}
    for k,xx in inputs.items():
        losses=[]
        grid=(.001,.01,.1,1.,10.)
        for v in grid:
            w,b=ridge(xx[tr],truth[tr],v)
            losses.append(float((xx[va]@w+b-truth[va]).square().mean()))
        decoders[k]=ridge(xx,truth,grid[int(np.argmin(losses))])
    # Holding the real-image features fixed leaves a rank-two velocity readout from the residual.
    U,_=torch.linalg.qr(decoders["image_error"][0][-z.shape[-1]:],mode="reduced")
    P=(U@U.T).float()
    result={"train":ids[trainpos].tolist(),"test":{}}
    for tag in ("primary","external"):
        with np.load(HERE/f"order-{tag}-reacher.npz") as f:
            target,mid,commands=(torch.from_numpy(f[k]) for k in ("end","middle","actions"))
            testids=f["ids"]
            if tag=="external":
                pre,prior=[torch.from_numpy(f[k]) for k in ("pre","prefix")]
        if tag=="primary":
            with np.load(HERE/"choice-branches-reacher.npz") as f:
                pre,prior=[torch.from_numpy(f[k]) for k in ("pre","prefix")]
        with np.load(HERE/"fresh-reacher.npz" if tag=="primary" else ROOT/"reacher"/"observations.npz") as f:
            loc=np.array([int(np.flatnonzero(f["eps"]==k)[0]) for k in testids])
            pos,v0,act=f["qpos"][2*loc],f["qvel"][2*loc],f["actions"][loc]
        assert not set(testids)&set(result["train"])
        env,_=environment("reacher")
        vs=[]
        try:
            for i in range(len(pos)):
                pair=[]
                for j in (0,1):
                    env.reset(seed=911+i)
                    env.set_state(pos[i].copy(),v0[i].copy())
                    env.env.task.target_qpos=None
                    for raw in np.concatenate([act[i,:10],act[i,10+5*j:15+5*j]]):
                        env.step(raw.astype(np.float64))
                    pair.append(env.info["qvel"].copy())
                vs.append(pair)
        finally:
            env.close()
        vs=torch.tensor(np.array(vs)).double()
        err={k:[] for k in decoders}
        outputs={}
        for j in (0,1):
            first=torch.cat([prior[:,-1:],commands[:,j:j+1]],1)
            second=m.action_encoder(torch.cat([first,commands[:,1-j:2-j]],1))
            h=pre[:,1:]
            ae=m.action_encoder(first)
            imagined=m.predict(h,ae)[:,-1]
            real=mid[:,j]
            residual=imagined-real
            decoder_inputs=features(real.double(),residual.double(),h.flatten(1).double(),ae.flatten(1).double())
            for k,(w,b) in decoders.items():
                err[k].append((decoder_inputs[k]@w+b-vs[:,j]).square().mean(1))
            component=residual@P
            rand,_=torch.linalg.qr(torch.randn((P.shape[0],2),generator=torch.Generator().manual_seed(5127)))
            for key,shift in {"observed":torch.zeros_like(real),"imagined":residual,"velocity":component,
                "without_velocity":residual-component,"random":(residual@rand)@rand.T,
                "shuffled":torch.nn.functional.normalize(component.roll(1,0),dim=1)*component.norm(dim=1,keepdim=True)}.items():
                outputs.setdefault(key,[]).append(m.predict(torch.cat([h,(real+shift)[:,None]],1),second)[:,-1])
        d={"ids":testids.tolist(),"velocity_mse":{k:torch.stack(v).mean(0).tolist() for k,v in err.items()},"outcomes":{}}
        for k,v in outputs.items():
            error=torch.stack(v,1).double()-target
            d["outcomes"][k]={"order":(error[:,0]-error[:,1]).square().sum(1).tolist(),"mse":error.square().mean((1,2)).tolist()}
        result["test"][tag]=d
    (HERE/"order-velocity-reacher.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
