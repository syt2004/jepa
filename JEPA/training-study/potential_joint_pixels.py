"""Short end-to-end LeWM pilot with an additive path coordinate and a matched detached-encoder control."""
import json
import sys
import numpy as np
import torch
from torch import nn

from choice_pixels import images,new_model,SIGReg
from method_pilot import HERE,ROOT
from single_center_pixels import predict_menu
from witness_switch import pair_metrics


class Potential(nn.Module):
    def __init__(self,d,commands):
        super().__init__()
        self.state=nn.Linear(192,d,bias=False)
        self.axes=nn.Parameter(torch.eye(d).repeat(5,1)/5**.5)
        actions=commands.flatten(0,-2).double()
        cov=actions.T@actions/len(actions)
        s,v=torch.linalg.eigh(cov)
        self.register_buffer("white",((v*(s+.01*s.mean()).rsqrt()[None])@v.T).float())
        self.ordinary=nn.Linear(d+5*d,d)

    def code(self,a):
        orth,_=torch.linalg.qr(self.axes,mode="reduced")
        return (a@self.white)@orth

    def step(self,z,a):
        return z+self.ordinary(torch.cat((z,a),-1))


@torch.no_grad()
def evaluate(m,p,frames,actions,off,physical,scale):
    m.eval()
    results={k:[] for k in ("native","summed","projected","ordinary","images","wrong_plan")}
    for rgb,raw in zip(frames,actions):
        start=m.encode({"pixels":images(rgb[:1,:1])})["emb"]
        goal=m.encode({"pixels":images(rgb[:,-1:])})["emb"][:,0]
        seq,_=predict_menu(m,start,raw[None])
        pred=seq[0,:,-1]
        actual=p.state(goal)
        v0=p.state(start[0,0]).expand(len(goal),-1)
        cmd=raw+off
        total=v0+p.code(cmd).sum(1)
        direct=v0
        for a in cmd.unbind(1):
            direct=p.step(direct,a)
        base=(pred[:,None]-goal[None]).double().square().sum(-1)
        ideal=(goal[:,None]-goal[None]).double().square().sum(-1)
        for key,est in (("summed",total),("projected",p.state(pred)),("ordinary",direct),
                        ("images",actual),("native",None),("wrong_plan",total.roll(1,0))):
            cost=ideal if key=="images" else base
            if est is not None:
                cost=cost+scale*(est[:,None]-actual[None]).double().square().sum(-1)
            results[key].append(cost.numpy())
    return {k:pair_metrics(np.stack(c),physical) for k,c in results.items()}


def run(mode,seed):
    torch.manual_seed(seed)
    with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
        fr=torch.from_numpy(f["frames"])
        actions=torch.from_numpy(f["actions"])
        ids,dist=f["groups"],f["dist"][80:]
    with np.load(ROOT/"prospective/pusht/observations.npz") as f:
        off=torch.tensor(f["mean"]/f["sd"]).float().repeat(5)
    m=new_model(actions.shape[-1],"native")
    p=Potential(2,actions[:64]+off)
    params=list(m.parameters())+list(p.parameters())
    opt=torch.optim.AdamW([{"params":m.parameters(),"lr":5e-5},{"params":p.parameters(),"lr":.001}],weight_decay=.001)
    reg=SIGReg()
    rng=torch.Generator().manual_seed(4589+seed)
    initial=next(m.encoder.parameters()).detach().clone()
    out={"train":ids[:64].tolist(),"held":ids[80:].tolist(),"mode":mode,"seed":seed,"steps":{}}
    for step in range(1,33):
        torch.manual_seed(seed*1009+step)
        group=torch.randperm(64,generator=rng)[:4]
        left=torch.randint(6,(4,),generator=rng)
        right=(left+torch.randint(1,6,(4,),generator=rng))%6
        ix=group.repeat(2)
        j=torch.cat((left,right))
        t=(torch.randint(3,(4,1),generator=rng)+torch.arange(4)).repeat(2,1)
        m.train()
        h=m.encode({"pixels":images(fr[ix[:,None],j[:,None],t])})["emb"]
        raw=actions[ix[:,None],j[:,None],t[:,:3]]
        ac=m.action_encoder(raw)
        base=(m.predict(h[:,:3],ac)-h[:,1:]).square().mean()+.09*reg(h.transpose(0,1))
        m.predictor.eval()
        m.pred_proj.eval()
        mid=m.predict(h[:,:2],ac[:,:2])[:,-1:]
        base=base+(m.predict(torch.cat((h[:,:2],mid),1),ac)[:,-1]-h[:,3]).square().mean()
        state=p.state(h.detach() if mode=="detached" else h)
        act=raw+off
        source=act.roll(1,0) if mode=="shuffled" else act
        command=p.code(source)
        starting=[0,1,2,0,1,0]
        ending=[1,2,3,2,3,3]
        prefix=torch.cat((torch.zeros_like(command[:,:1]),command.cumsum(1)),1)
        e=state[:,ending]-state[:,starting]-(prefix[:,ending]-prefix[:,starting])
        horizon=torch.tensor([j-i for i,j in zip(starting,ending)],dtype=e.dtype)
        law=(e.square().mean(-1)/horizon).mean()
        # A matched ordinary latent predictor uses identical visual coordinates, data and
        # endpoint scales. Stop here so its auxiliary regression does not move the encoder.
        anchor=state.detach()
        one=p.step(anchor[:,:3],act)
        two=p.step(one[:,:2],act[:,1:])
        ordinary=(one-anchor[:,1:]).square().mean()+(two-anchor[:,2:]).square().mean()
        loss=base+law+ordinary
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if step in (16,32):
            # Estimate the relative motion units on original fit episodes in evaluation mode,
            # using only their images. BatchNorm training-mode scale can differ substantially.
            with torch.no_grad():
                m.eval()
                cal=torch.cat([m.encode({"pixels":images(chunk)})["emb"] for chunk in fr[:32,0,:2].split(4)])
                dz=cal[:,1]-cal[:,0]
                scale=(dz.square().sum()/p.state(dz).square().sum().clamp_min(1e-10)).item()
            stats=evaluate(m,p,fr[80:],actions[80:],off,dist,scale)
            out["steps"][str(step)]={"scale":scale,"scores":stats,"encoder_delta":float((initial-next(m.encoder.parameters()).detach()).abs().max())}
            assert out["steps"][str(step)]["encoder_delta"]>0
            (HERE/f"potential-joint-{mode}-{seed}.json").write_text(json.dumps(out,allow_nan=False))
            print(mode,seed,step,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    assert sys.argv[1] in ("joint","detached","shuffled")
    run(sys.argv[1],int(sys.argv[2]))
