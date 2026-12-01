"""Jointly train a LeWM and its menu-center correction with one labeled plan per reset."""
import json
import sys
import numpy as np
import torch
from choice_pixels import images,new_model,SIGReg
from method_pilot import HERE
from witness_switch import pair_metrics


def predict_menu(model,z,commands):
    b,k,T,_=commands.shape
    a=model.action_encoder(commands.flatten(0,1))
    h=z[:,:1].repeat_interleave(k,0)
    for j in range(T):
        x=model.predictor(h[:,-3:],a[:,max(0,j-2):j+1])[:,-1]
        feat=model.pred_proj.net[:-1](x)
        endpoint=model.pred_proj.net[-1](feat)
        h=torch.cat((h,endpoint[:,None]),1)
    return h[:,1:].reshape(b,k,T,-1),feat.reshape(b,k,-1)


@torch.no_grad()
def test(model,readout,raw,act,dist):
    model.eval()
    outputs={k:[] for k in ("native","adjusted","oracle","images")}
    for i in range(len(raw)):
        z=model.encode({"pixels":images(raw[i,:1,:1])})["emb"]
        y=model.encode({"pixels":images(raw[i,:,-1:])})["emb"][:,0].double()
        p,f=predict_menu(model,z,act[i:i+1])
        p=p[0,:,-1].double()
        shift=readout(f.mean(1)).double()
        for k,q in (("native",p),("adjusted",p+shift),("oracle",p+(y-p).mean(0)),("images",y)):
            outputs[k].append((q[:,None]-y[None]).square().mean(-1).numpy())
    return {k:pair_metrics(np.stack(c),dist) for k,c in outputs.items()}


def run(seed,mode):
    assert mode in ("ordinary","single","raw","wrong")
    with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
        frames=torch.from_numpy(f["frames"])
        u=torch.from_numpy(f["actions"])
        dist,ids=f["dist"],f["groups"]
    torch.manual_seed(seed)
    model=new_model(u.shape[-1],"native")
    head=torch.nn.Linear(model.pred_proj.net[-1].in_features,192)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    sig=SIGReg()
    params=list(model.parameters())+list(head.parameters())
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.001)
    initial=next(model.encoder.parameters()).detach().clone()
    generator=torch.Generator().manual_seed(4589+seed)
    # One fixed labeled trajectory per training pose; the remaining five supply only actions.
    chosen=torch.randint(6,(64,),generator=generator)
    for step in range(24):
        ix=torch.randperm(64,generator=generator)[:8]
        aidx=chosen[ix]
        row=torch.arange(len(ix))
        model.train()
        torch.manual_seed(seed*1009+step)
        enc=model.encode({"pixels":images(frames[ix,aidx]),"action":u[ix,aidx]})
        z,a=enc["emb"],enc["act_emb"]
        teacher=[model.predict(z[:,:3],a[:,:3])]
        for j in (3,4):
            teacher.append(model.predict(z[:,j-2:j+1],a[:,j-2:j+1])[:,-1:])
        model.predictor.eval()
        model.pred_proj.eval()
        rollout,feat=predict_menu(model,z,u[ix])
        factual=rollout[row,aidx]
        loss=(factual-z[:,1:]).square().mean()+(torch.cat(teacher,1)-z[:,1:]).square().mean()+.09*sig(z.transpose(0,1))
        if mode!="ordinary":
            endpoints=rollout[:,:,-1]
            reference={"single":factual[:,-1],"raw":endpoints.mean(1),"wrong":endpoints[row,(aidx+1)%6]}[mode]
            label=(z[:,-1]-reference).detach()
            loss=loss+(head(feat.mean(1))-label).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
    changed=float((initial-next(model.encoder.parameters()).detach()).abs().max())
    assert changed>0
    out={"seed":seed,"mode":mode,"steps":24,"encoder_delta":changed,"labeled":chosen.tolist(),"train":ids[:64].tolist(),
         "test":ids[80:].tolist(),"scores":test(model,head,frames[80:],u[80:],dist[80:])}
    if mode=="ordinary":
        assert out["scores"]["native"]==out["scores"]["adjusted"]
    (HERE/f"single-center-pixels-{seed}-{mode}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for mode in sys.argv[2:]:
        run(int(sys.argv[1]),mode)
