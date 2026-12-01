"""From-scratch Cube run using actual intermediate images as competing goals."""
import json
import sys
import numpy as np
import torch
from choice_pixels import prepare,images,new_model,SIGReg,evaluate
from method_pilot import HERE
from witness_switch import training_term,pair_metrics


@torch.no_grad()
def delayed(m,train):
    with np.load(HERE/"postponed-rgb-cube.npz") as rgb,np.load(HERE/"choice-branches-cube.npz") as p,np.load(HERE/"motion-follow-cube.npz") as q:
        np.testing.assert_array_equal(rgb["ids"],p["ids"])
        np.testing.assert_array_equal(rgb["ids"],q["ids"])
        keep=~np.isin(rgb["ids"],train)
        def encode(k):
            return torch.cat([m.encode({"pixels":images(x)})["emb"] for x in torch.from_numpy(rgb[k][keep]).split(2)])
        pre,y=encode("pre"),encode("end")
        prev,act,last=[torch.from_numpy(v[keep]) for v in (p["prefix"],p["branches"],q["action"])]
        dist,ids=q["dist"][keep],q["ids"][keep]
    n,k=y.shape[:2]
    h=pre[:,1:].repeat_interleave(k,0)
    controls=m.action_encoder(torch.cat((prev[:,-1:].repeat_interleave(k,0),act.reshape(n*k,1,-1),last.repeat_interleave(k,0)),1))
    mid=m.predict(h,controls[:,:2])[:,-1:]
    end=m.predict(torch.cat((h,mid),1),controls)[:,-1].reshape_as(y).double()
    cost=(end[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
    return {"ids":ids.tolist(),**pair_metrics(cost,dist)}


def run(seed,mode):
    assert mode in ("ordinary","repair","mirror","matched_hinge")
    raw,u,plans,ids=prepare("cube")
    torch.manual_seed(seed)
    m=new_model(u.shape[-1],"native")
    init=next(m.encoder.parameters()).detach().clone()
    sig=SIGReg()
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
    generator=torch.Generator().manual_seed(seed+315)
    for step in range(24):
        ix=torch.randperm(64,generator=generator)[:8]
        m.train()
        torch.manual_seed(seed*1009+step)
        encoded=m.encode({"pixels":images(raw[ix]),"action":u[ix]})
        z,a=encoded["emb"],encoded["act_emb"]
        teacher=[m.predict(z[:,:3],a[:,:3])]
        for j in (3,4):
            teacher.append(m.predict(z[:,j-2:j+1],a[:,j-2:j+1])[:,-1:])
        m.predictor.eval()
        m.pred_proj.eval()
        h=z[:,:1]
        for j in range(5):
            ac=a[:,max(0,j-2):j+1]
            h=torch.cat((h,m.predict(h[:,-3:],ac)[:,-1:]),1)
        loss=(torch.cat(teacher,1)-z[:,1:]).square().mean()+(h[:,1:]-z[:,1:]).square().mean()+.09*sig(z.transpose(0,1))
        if mode!="ordinary":
            loss=loss+training_term(h[:,1:],z[:,1:],mode)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    change=float((init-next(m.encoder.parameters()).detach()).abs().max())
    assert change>0
    out={"seed":seed,"mode":mode,"steps":24,"encoder_change":change,"train":ids[:64].tolist(),"plans":ids[96:].tolist(),
         "scores":evaluate(m,raw,u,plans),"follow":delayed(m,ids[:64])}
    (HERE/f"witness-pixels-cube-{seed}-{mode}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(int(sys.argv[1]),sys.argv[2])
