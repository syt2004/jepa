"""From-scratch paired pixel experiment on held-out repeated PushT reset poses."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from choice_pixels import new_model,images,SIGReg
from lost_partial_goal import terminal
from method_pilot import HERE
from single_center_pixels import predict_menu
from witness_switch import pair_metrics


@torch.no_grad()
def evaluate(model,frames,actions,physical):
    model.eval()
    costs=[]
    ideal=[]
    for row,cmd in zip(frames,actions):
        start=model.encode({"pixels":images(row[:1,:1])})["emb"]
        goal=model.encode({"pixels":images(row[:,-1:])})["emb"][:,0].double()
        seq,_=predict_menu(model,start,cmd[None])
        q=seq[0,:,-1].double()
        costs.append((q[:,None]-goal[None]).square().mean(-1).numpy())
        ideal.append((goal[:,None]-goal[None]).square().mean(-1).numpy())
    return {"imagined":pair_metrics(np.stack(costs),physical),"observed":pair_metrics(np.stack(ideal),physical)}


def run(mode):
    seed=117
    with np.load(HERE/"logged-forks-raw-pusht.npz") as raw:
        frames=torch.from_numpy(raw["frames"])
        actions=torch.from_numpy(raw["actions"])
        ids=raw["groups"]
        phys=raw["dist"][80:]
    assert len(np.unique(ids))==len(ids)
    torch.manual_seed(seed)
    m=new_model(actions.shape[-1],"native")
    reg=SIGReg()
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
    rng=torch.Generator().manual_seed(4589+seed)
    arm=torch.randint(actions.shape[1],(64,),generator=rng)
    result={"train":ids[:64].tolist(),"test":ids[80:].tolist(),"action_index":arm.tolist(),"scores":{}}
    counts=torch.zeros(4,dtype=torch.long)
    init=next(m.encoder.parameters()).detach().clone()
    for j in range(65):
        if j in (0,24,64):
            result["scores"][str(j)]=evaluate(m,frames[80:],actions[80:],phys)
            result["counts"]=counts.tolist()
            result["encoder_delta"]=float((next(m.encoder.parameters()).detach()-init).abs().max())
            assert not j or result["encoder_delta"]>0
            (HERE/f"partial-pixels-pusht-{mode}.json").write_text(json.dumps(result,allow_nan=False))
            print(mode,j,flush=True)
        if j==64:
            break
        m.train()
        torch.manual_seed(seed*1009+j)
        ix=torch.randperm(64,generator=rng)[:8]
        t=torch.randint(3,(8,1),generator=rng)+torch.arange(4)
        h=m.encode({"pixels":images(frames[ix[:,None],arm[ix,None],t])})["emb"]
        u=actions[ix[:,None],arm[ix,None],t[:,:3]]
        act=m.action_encoder(u)
        direct=m.predict(h[:,:3],act)
        loss=(direct-h[:,1:]).square().mean()+.09*reg(h.transpose(0,1))
        m.predictor.eval()
        m.pred_proj.eval()
        mid=m.predict(h[:,:2],act[:,:2])[:,-1:]
        z=torch.cat((h[:,:2],mid),1)
        last=terminal(m,z,act)
        loss=loss+(last-h[:,3]).square().mean()
        goal=h[:,3].detach()
        with torch.no_grad():
            # Directions from other factual clips in the batch; no other outcome from this pose.
            movements=torch.cat((h[:,1:]-h[:,:-1],h[:,2:]-h[:,:-2],h[:,3:]-h[:,:1]),1)
            v=F.normalize(torch.cat([movements.roll(s,0) for s in range(1,len(ix))],1),dim=-1)
            cmds=torch.stack([torch.cat((u[:,:2],u[:,2:].roll(s,0)),1) for s in (1,2,3,4,5)],1)
            b,k,n,d=cmds.shape
            bank=m.action_encoder(cmds.reshape(b*k,n,d))
            def bound(context):
                ctx=context.repeat_interleave(k,0)
                q=terminal(m,ctx,bank).reshape(b,k,-1)
                return ((q-goal[:,None])@v.transpose(1,2)).abs().amin(1)
            r=terminal(m,h[:,:3],act)
            clean=((v@(r-goal)[:,:,None]).squeeze(-1).abs()<=bound(h[:,:3]))
            limit=bound(z)
            fail=(v@(last-goal)[:,:,None]).squeeze(-1).abs()>limit
            counts+=torch.tensor([clean.numel(),int(clean.sum()),int(fail.sum()),int((clean&fail).sum())])
        if mode!="two":
            e=(v@(last-goal)[:,:,None]).squeeze(-1)
            violation=(e.abs()-limit).clamp_min(0).square()
            gate=clean.roll(clean.shape[1]//2,1) if mode=="swap" else clean
            aux=(gate*violation).mean()
            # Apply the auxiliary gradient only through the predicted intermediate state.
            g=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
            target=(mid.detach()-h[:,2:3].detach())*(2/mid.numel())
            loss=loss+(mid*(g*target.norm()/g.norm().clamp_min(1e-20))).sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()


if __name__=="__main__":
    torch.set_num_threads(2)
    for key in sys.argv[1:]:
        assert key in ("two","lost","swap")
        run(key)
