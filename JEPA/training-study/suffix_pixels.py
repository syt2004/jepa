"""Train the LeWM pixel encoder and a candidate-dependent middle-state read from scratch."""
import json
import sys
import torch
from choice_pixels import images,new_model,SIGReg
from method_pilot import HERE
from source_transport import data
from spatial_choice import score
from suffix_read import Reader


def run(seed,modes):
    raw,u,ids,views=data("tworooms",lambda frames:frames)
    assert all(set(ids).isdisjoint(v[0]) for v in views.values())
    for mode in modes:
        torch.manual_seed(seed)
        m=new_model(u.shape[-1],"native")
        reader=Reader(192,u.shape[-1])
        initial=next(m.encoder.parameters()).detach().clone()
        reg=SIGReg()
        opt=torch.optim.AdamW([{"params":m.parameters(),"lr":5e-5},{"params":reader.parameters(),"lr":.002}],weight_decay=.001)
        gen=torch.Generator().manual_seed(seed+315)
        def edit(mid,last,cmd,prior):
            if mode=="two":
                return mid
            return mid+reader(mid-last,cmd if mode=="next" else prior)
        for step in range(24):
            torch.manual_seed(seed*1009+step)
            m.train()
            b=torch.randperm(len(raw),generator=gen)[:8]
            t=torch.randint(3,(8,1),generator=gen)+torch.arange(4)
            z=m.encode({"pixels":images(raw[b[:,None],t])})["emb"]
            cmd=u[b[:,None],t[:,:3]]
            a=m.action_encoder(cmd)
            direct=m.predict(z[:,:3],a)
            loss=(direct-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
            m.predictor.eval()
            m.pred_proj.eval()
            mid=m.predict(z[:,:2],a[:,:2])[:,-1]
            read=edit(mid,z[:,1],cmd[:,2],cmd[:,1])
            last=m.predict(torch.cat((z[:,:2],read[:,None]),1),a)[:,-1]
            loss=loss+(last-z[:,3]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(reader.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            m.eval()
            def encode(frames):
                codes=[]
                for f in frames.reshape(-1,*frames.shape[-3:]).split(8):
                    codes.append(m.encode({"pixels":images(f[:,None])})["emb"][:,0])
                return torch.cat(codes).reshape(*frames.shape[:-3],-1)
            out={"seed":seed,"train":ids,"ids":{k:v[0] for k,v in views.items()},"scores":{},
                 "encoder_weight_change":float((next(m.encoder.parameters())-initial).abs().max())}
            assert out["encoder_weight_change"]>0
            for tag,(_,start,cmd,goals,truth) in views.items():
                n,k=cmd.shape[:2]
                flat=cmd.flatten(0,1)
                a=m.action_encoder(flat)
                z=encode(start)[:,None].repeat_interleave(k,0)
                for j in range(a.shape[1]):
                    history=z[:,-3:]
                    if j:
                        read=edit(z[:,-1],z[:,-2],flat[:,j],flat[:,j-1])
                        history=torch.cat((history[:,:-1],read[:,None]),1)
                    q=m.predict(history,a[:,max(0,j-2):j+1])[:,-1:]
                    z=torch.cat((z,q),1)
                out["scores"][tag]=score(z[:,-1].reshape(n,k,-1),encode(goals),truth,tag)
            (HERE/f"suffix-pixels-{seed}-{mode}.json").write_text(json.dumps(out,allow_nan=False))
        print(mode,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(int(sys.argv[1]),sys.argv[2:])
