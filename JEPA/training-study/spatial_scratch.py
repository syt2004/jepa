"""Test whether spatial action supervision changes a randomly initialized LeWM encoder."""
import json
import sys
import torch
from choice_pixels import prepare,images,new_model,SIGReg
from method_pilot import HERE
from spatial_choice import build,separated,bridge,train,evaluation
from source_transport import Dynamics


def run(task,seed,steps,modes):
    raw,u,_,train_ids=prepare(task)
    basis=torch.linalg.qr(torch.randn(192,8,generator=torch.Generator().manual_seed(5819))).Q
    for mode in modes:
        torch.manual_seed(seed)
        model=new_model(u.shape[-1],"native")
        # Auxiliary initialization is identical in both arms, as is every subsequent minibatch.
        auxiliary=Dynamics(u.shape[-1],8,16)
        opt=torch.optim.AdamW([{"params":model.parameters(),"lr":5e-5},{"params":auxiliary.parameters(),"lr":.002}],weight_decay=.001)
        generator=torch.Generator().manual_seed(seed+315)
        sig=SIGReg()
        init=next(model.encoder.parameters()).detach().clone()
        for j in range(0 if mode=="initial" else steps):
            model.train()
            idx=torch.randperm(64,generator=generator)[:8]
            t=torch.randint(3,(8,1),generator=generator)+torch.arange(4)
            torch.manual_seed(seed*1009+j)
            x=images(raw[idx[:,None],t]).flatten(0,1)
            f=model.encoder(x,interpolate_pos_encoding=True).last_hidden_state
            z=model.projector(f[:,0]).reshape(8,4,-1)
            cmd=u[idx[:,None],t[:,:3]]
            ac=model.action_encoder(cmd)
            pred=model.predict(z[:,:3],ac)
            loss=(pred-z[:,1:]).square().mean()+.09*sig(z.transpose(0,1))
            model.predictor.eval()
            model.pred_proj.eval()
            mid=model.predict(z[:,:2],ac[:,:2])[:,-1:]
            last=model.predict(torch.cat((z[:,:2],mid),1),ac)[:,-1]
            loss=loss+(last-z[:,3]).square().mean()
            if mode=="joint":
                p=(f[:,1:]@basis).transpose(1,2).reshape(8,4,8,16,16)
                # Only source frames define preprocessing, and future targets stop gradients.
                mu=p[:,0].mean(0).detach()
                scale=(p[:,0]-mu).square().mean().sqrt().clamp_min(1e-5).detach()
                normalized=(p-mu)/scale
                future,_=auxiliary(normalized[:,0],cmd,"delta")
                loss=loss+(future-normalized[:,1:].detach()).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(auxiliary.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        change=float((next(model.encoder.parameters()).detach()-init).abs().max())
        assert mode=="initial" or change>0
        model,x,actions,ids,views=build(task,model)
        assert ids==train_ids[:64].tolist()
        p,z=separated(x)
        mu=p.mean((0,1))
        scale=(p-mu).square().mean().sqrt().clamp_min(1e-8)
        pc,lpc=bridge(p,z)
        cp,lcp=bridge(z,p)
        order=torch.arange(256)
        head=train((p-mu)/scale,actions,seed,order,160)
        out={"train":ids,"ids":{k:v[0] for k,v in views.items()},"change":change,"training_updates":0 if mode=="initial" else steps,
             "scores":evaluation(model,head,views,mu,scale,order,pc,cp)}
        (HERE/f"spatial-scratch-{task}-{seed}-{mode}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,mode,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],int(sys.argv[2]),24,sys.argv[3:])
