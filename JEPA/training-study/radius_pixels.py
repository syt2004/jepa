"""Joint training of the LeWM encoder, predictor and the scalar anchor-cost residual."""
import json
import sys
import torch
from choice_pixels import prepare,images,new_model,SIGReg
from method_pilot import HERE
from motion_pixels import branch_scores


def run(task,seed,mode,steps=24):
    assert mode in ("ordinary","radius","wrong")
    raw,u,_,ids=prepare(task)
    torch.manual_seed(seed)
    model=new_model(u.shape[-1],"native")
    width=model.pred_proj.net[-1].in_features
    head=torch.nn.Linear(width,1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    sig=SIGReg()
    params=list(model.parameters())+list(head.parameters())
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+315)
    initial=next(model.encoder.parameters()).detach().clone()
    losses=[]
    for step in range(steps):
        b=torch.randperm(64,generator=gen)[:8]
        t=torch.randint(3,(8,1),generator=gen)+torch.arange(4)
        model.train()
        torch.manual_seed(seed*1009+step)
        enc=model.encode({"pixels":images(raw[b[:,None],t]),"action":u[b[:,None],t[:,:3]]})
        z,a=enc["emb"],enc["act_emb"]
        loss=(model.predict(z[:,:3],a)-z[:,1:]).square().mean()+.09*sig(z.transpose(0,1))
        model.predictor.eval()
        model.pred_proj.eval()
        mid=model.predict(z[:,:2],a[:,:2])[:,-1:]
        hidden=model.predictor(torch.cat((z[:,:2],mid),1),a)[:,-1]
        features=model.pred_proj.net[:-1](hidden)
        p=model.pred_proj.net[-1](features)
        loss=loss+(p-z[:,3]).square().mean()
        with torch.no_grad():
            radius=(z[:,3]-z[:,1]).square().mean(1,keepdim=True)
            target=radius-(p-z[:,1]).square().mean(1,keepdim=True)
            if mode=="wrong":
                target=target.roll(1,0)
        extra=(head(features)-target).square().mean()/radius.mean().clamp_min(1e-4)
        losses.append(float(extra.detach()))
        if mode!="ordinary":
            loss=loss+extra
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
    delta=float((initial-next(model.encoder.parameters()).detach()).abs().max())
    assert delta>0
    result=branch_scores(model,task,ids[:64],task=="reacher",radial_head=head)
    if mode=="ordinary":
        torch.testing.assert_close(torch.tensor(result["regret"]),torch.tensor(result["radial_regret"]))
    out={"seed":seed,"steps":steps,"train":ids[:64].tolist(),"encoder_delta":delta,"loss":losses,"branch":result}
    (HERE/f"radius-pixels-{task}-{seed}-{mode}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
