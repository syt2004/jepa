"""Paired end-to-end small-budget test on the original Cube image trajectories."""
import json
import sys
import numpy as np
import torch
from choice_pixels import prepare,images,new_model,evaluate,SIGReg
from method_pilot import HERE
from motion_train import choose
from postponed_choice import directions


@torch.no_grad()
def follow_pixels(model,training):
    with np.load(HERE/"postponed-rgb-cube.npz") as rgb,np.load(HERE/"choice-branches-cube.npz") as p,np.load(HERE/"motion-follow-cube.npz") as q:
        np.testing.assert_array_equal(rgb["ids"],p["ids"])
        np.testing.assert_array_equal(rgb["ids"],q["ids"])
        keep=~np.isin(rgb["ids"],training)
        ids=rgb["ids"][keep].tolist()
        def encode(key):
            x=torch.from_numpy(rgb[key][keep])
            return torch.cat([model.encode({"pixels":images(v)})["emb"] for v in x.split(2)])
        pre,y=encode("pre"),encode("end").double()
        prev,cmd,last=[torch.from_numpy(v[keep]) for v in (p["prefix"],p["branches"],q["action"])]
        dist=q["dist"][keep]
    n,k=y.shape[:2]
    h=pre[:,1:].repeat_interleave(k,0)
    a=model.action_encoder(torch.cat([prev[:,-1:].repeat_interleave(k,0),cmd.reshape(n*k,1,-1),last.repeat_interleave(k,0)],1))
    middle=model.predict(h,a[:,:2])[:,-1:]
    post=model.predict(torch.cat((h,middle),1),a)[:,-1].reshape_as(y).double()
    cost=(post[:,:,None]-y[:,None]).square().mean(-1).numpy()
    picked,best=choose(cost,dist,True)
    return {"ids":ids,"regret":(picked-best).mean(1).tolist()}


def objective(model,z,a,zero,mode):
    timeline=z[:,:1]
    for step in range(3):
        nxt=model.predict(timeline,a[:,:step+1])[:,-1:]
        timeline=torch.cat((timeline,nxt),1)
    factual=(timeline[:,-1]-z[:,-1]).square().mean()
    middle=model.predict(z[:,:2],a[:,:2])[:,-1]
    e=z[:,2]-middle
    now,future,v,_=directions(model,z.detach(),a.detach(),zero.detach())
    axis=v
    if mode=="mirror":
        err=e.detach().double()
        unit=torch.nn.functional.normalize(err-now*(err*now).sum(1,keepdim=True),dim=1,eps=1e-16)
        axis=2*unit*(v*unit).sum(1,keepdim=True)-v
        torch.testing.assert_close((axis*err).sum(1),(v*err).sum(1),rtol=1e-6,atol=1e-8)
    if mode=="future":
        axis=future
    extra=(axis.float()*e).sum(1).square().mean()
    return factual if mode=="ordinary" else factual+extra


def run(seed,steps,modes):
    with np.load(HERE/"postponed-rgb-cube.npz") as replay:
        if len(replay["ids"])!=48 or not {"pre","end"}.issubset(replay.files):
            raise ValueError("Incomplete Cube replay images for the delayed-goal evaluation")
    raw,u,plans,groups=prepare("cube")
    for mode in modes:
        assert mode in ("later","future","mirror","ordinary")
        path=HERE/f"postponed-pixels-cube-{seed}-{steps}-{mode}.json"
        if path.exists():
            continue
        torch.manual_seed(seed)
        m=new_model(u.shape[-1],"native")
        initial=next(m.encoder.parameters()).detach().clone()
        sig=SIGReg()
        opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
        gen=torch.Generator().manual_seed(seed+315)
        for step in range(steps):
            b=torch.randperm(64,generator=gen)[:8]
            t=torch.randint(3,(8,1),generator=gen)+torch.arange(4)
            m.train()
            torch.manual_seed(seed*1009+step)
            controls=u[b[:,None],t[:,:3]]
            encoded=m.encode({"pixels":images(raw[b[:,None],t]),"action":controls})
            z,a=encoded["emb"],encoded["act_emb"]
            pred=m.predict(z[:,:3],a)
            loss=(pred-z[:,1:]).square().mean()+.09*sig(z.transpose(0,1))
            m.predictor.eval()
            m.pred_proj.eval()
            with torch.no_grad():
                zero=m.action_encoder(torch.zeros_like(controls[:,:1]))[:,0]
            loss=loss+objective(m,z,a,zero,mode)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        change=float((next(m.encoder.parameters()).detach()-initial).abs().max())
        assert change>0
        scores=evaluate(m,raw,u,plans)
        result={"seed":seed,"mode":mode,"steps":steps,"train":groups[:64].tolist(),"val":groups[64:96].tolist(),
                "plans":groups[96:].tolist(),"encoder_delta":change,"scores":scores,"follow":follow_pixels(m,groups[:64])}
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.replace(path)
        print(seed,mode,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
