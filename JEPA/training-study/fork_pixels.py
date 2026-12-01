"""From-scratch experiment on independent, physically executed PushT forks."""
import json
import sys
import numpy as np
import torch
from choice_pixels import images,new_model,SIGReg
from choice_cycles import geometry_loss,triples
from fork_switch_fit import indices,switch_loss
from method_pilot import HERE
from witness_switch import pair_metrics


def predictions(m,z,a):
    h=z[:,:1]
    for j in range(a.shape[1]):
        ac=a[:,max(0,j-2):j+1]
        h=torch.cat((h,m.predict(h[:,-3:],ac)[:,-1:]),1)
    return h[:,1:]


@torch.no_grad()
def scores(m,frames,actions,dist):
    m.eval()
    goals,pred=[],[]
    for group in range(len(frames)):
        reset=m.encode({"pixels":images(frames[group,:1,:1])})["emb"]
        goal=m.encode({"pixels":images(frames[group,:,-1:])})["emb"][:,0]
        command=m.action_encoder(actions[group])
        p=predictions(m,reset.expand(len(goal),-1,-1),command)[:,-1]
        pred.append(p)
        goals.append(goal)
    y=torch.stack(goals).double()
    p=torch.stack(pred).double()
    def score(x):
        c=(x[:,:,None]-y[:,None]).square().mean(-1).numpy()
        return pair_metrics(c,dist)
    sv=torch.linalg.svdvals(y.flatten(0,1)-y.mean((0,1)))
    prob=sv/sv.sum().clamp_min(1e-12)
    return {"pred":score(p),"end":score(y),"effective_rank":float(torch.exp(-(prob*prob.clamp_min(1e-12).log()).sum()))}


def run(seed,mode):
    assert mode in ("ordinary","repair","mirror","matched_hinge","cycle","pair")
    with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
        raw=torch.from_numpy(f["frames"])
        u=torch.from_numpy(f["actions"])
        groups=f["groups"]
        dist=f["dist"]
    assert len(groups)==112 and len(set(groups))==112
    torch.manual_seed(seed)
    m=new_model(u.shape[-1],"native")
    init=next(m.encoder.parameters()).detach().clone()
    sig=SIGReg()
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
    rng=torch.Generator().manual_seed(seed+12841)
    i=indices(6)
    candidates,queries=triples(6)
    for step in range(24):
        # Six distinct reset poses for SIGReg. One additionally contributes five
        # sibling plans so the auxiliary loss has genuine same-origin alternatives.
        poses=torch.randperm(64,generator=rng)[:6]
        paths=torch.randint(6,(6,),generator=rng)
        siblings=torch.arange(6)[torch.arange(6)!=paths[0]]
        batch=torch.cat((poses,poses[0].repeat(5)))
        act=torch.cat((paths,siblings))
        menu=torch.tensor([0,6,7,8,9,10])
        m.train()
        torch.manual_seed(seed*1087+step)
        enc=m.encode({"pixels":images(raw[batch,act]),"action":u[batch,act]})
        z,a=enc["emb"],enc["act_emb"]
        teacher=[m.predict(z[:,:3],a[:,:3])]
        for j in (3,4):
            teacher.append(m.predict(z[:,j-2:j+1],a[:,j-2:j+1])[:,-1:])
        m.predictor.eval()
        m.pred_proj.eval()
        # Share the SAME first observed image for all six sibling forecasts.
        shared=z[:,:1].clone()
        shared[6:]=z[0,:1].expand(5,-1,-1)
        p=predictions(m,shared,a)
        loss=(torch.cat(teacher,1)-z[:,1:]).square().mean()+(p-z[:,1:]).square().mean()+.09*sig(z[:6].transpose(0,1))
        if mode!="ordinary":
            pred=p[menu,-1][None]
            target=z[menu,-1].detach()[None]
            if mode in ("cycle","pair"):
                loss=loss+geometry_loss(pred,target,target,candidates,queries,mode)
            else:
                # The image-only branches do not inspect a physical distance.
                loss=loss+switch_loss(pred,target,None,mode,i)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    delta=float((init-next(m.encoder.parameters()).detach()).abs().max())
    assert delta>0
    out={"seed":seed,"mode":mode,"steps":24,"train":groups[:64].tolist(),"test":groups[80:].tolist(),
         "encoder_change":delta,"scores":scores(m,raw[80:],u[80:],dist[80:])}
    (HERE/f"fork-pixels-pusht-{seed}-{mode}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(int(sys.argv[1]),sys.argv[2])
