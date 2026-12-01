"""Small paired pixel-to-prediction LeWM training run, with physical plan selection as the comparator."""
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from transformers import ViTConfig,ViTModel
from method_pilot import HERE,ROOT,model_for
from transition_plans import plans
from data import read
from module import ARPredictor,Embedder,MLP,SIGReg
from jepa import JEPA


def images(raw):
    px=raw.permute(0,1,4,2,3).float()/255
    return (px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]


def prepare(task):
    assert task in ("tworooms","reacher","cube")
    p,loc,groups,alternatives=plans(task)
    with np.load(HERE/f"fresh-{task}.npz") as f:
        testing=f["eps"][:32]
        testframes=f["idx"][:32]
        expected=f["anchors"][:32,[0]][:,0]
    with np.load(HERE/f"separation-holdout-{task}.npz") as f:
        blocked=set(f["eps"].tolist())|set(testing)|set(groups)
    def choose(lengths):
        candidates=np.array([q for q in range(256) if lengths[q]>=26 and q not in blocked])
        train=np.random.default_rng(811730).choice(candidates,64,replace=False)
        return np.r_[train,testing,p["eps"][loc]]
    points=dict(zip(testing.tolist(),testframes.tolist()))
    points.update(zip(p["eps"][loc].tolist(),p["idx"][loc].tolist()))
    raw,a,_,_,e,_,_=read(task,episode_selector=choose,episode_limit=384,anchor_frames=True,recorded_indices=points)
    assert len(set(e))==len(e) and list(e[96:])==groups
    np.testing.assert_allclose(a[96:],p["actions"][loc],rtol=0,atol=0)
    native=model_for(task,a.shape[-1]).eval()
    with torch.no_grad():
        for i,frame,truth in [(64,0,expected[0]),(96,0,p["start"][loc[0]]),(96,5,p["goal"][loc[0]])]:
            emb=native.encode({"pixels":images(torch.from_numpy(raw[i:i+1,frame:frame+1]))})["emb"][0,0]
            np.testing.assert_allclose(emb.numpy(),np.asarray(truth).reshape(-1),rtol=3e-4,atol=2e-4)
    norm=lambda x:torch.tensor((x-p["mean"])/p["sd"],dtype=torch.float32)
    return torch.from_numpy(raw),norm(a).reshape(len(e),5,-1),norm(alternatives).reshape(len(groups),6,5,-1),e


def new_model(action_dim,motion=None):
    cfg=json.loads((HERE.parent/"le-wm/local-pusht/config.json").read_bytes())
    def args(k):
        return {a:b for a,b in cfg[k].items() if a not in ("_target_","norm_fn")}
    vit=ViTModel(ViTConfig(hidden_size=192,intermediate_size=768,num_attention_heads=3,num_hidden_layers=12,
                           image_size=224,patch_size=14),add_pooling_layer=False)
    kind=JEPA
    if motion is not None:
        from motion_predictor import MotionJEPA
        kind=MotionJEPA
    model=kind(vit,ARPredictor(**args("predictor")),Embedder(input_dim=action_dim,emb_dim=192),
                MLP(**args("projector"),norm_fn=torch.nn.BatchNorm1d),
                MLP(**args("pred_proj"),norm_fn=torch.nn.BatchNorm1d))
    if motion is not None:
        model.configure(motion)
    return model


@torch.no_grad()
def evaluate(m,raw,u,plans):
    m.eval()
    z=torch.cat([m.encode({"pixels":images(v)})["emb"] for v in raw[64:96].split(2)])
    act=m.action_encoder(u[64:96])
    state=z[:,:1]
    for j in range(5):
        nxt=m.predict(state[:,-3:],act[:,max(0,j-2):j+1])[:,-1:]
        state=torch.cat([state,nxt],1)
    copy=(z[:,:1]-z[:,1:]).square().mean((1,2))
    err=(state[:,1:]-z[:,1:]).square().mean((1,2))
    centered=z.flatten(0,1)-z.flatten(0,1).mean(0)
    sv=torch.linalg.svdvals(centered.double())
    prob=sv/sv.sum().clamp_min(1e-20)
    erank=float(torch.exp(-(prob*prob.clamp_min(1e-20).log()).sum()))
    endpoints=torch.cat([m.encode({"pixels":images(v[:,[0,5]])})["emb"] for v in raw[96:].split(4)])
    costs=[]
    for h,ac in zip(endpoints.split(8),plans.split(8)):
        n,k=ac.shape[:2]
        ac=m.action_encoder(ac.flatten(0,1))
        state=h[:,:1].repeat_interleave(k,0)
        for j in range(5):
            nxt=m.predict(state[:,-3:],ac[:,max(0,j-2):j+1])[:,-1:]
            state=torch.cat([state,nxt],1)
        costs.extend((state[:,-1].reshape(n,k,-1)-h[:,1:2]).square().mean(-1).tolist())
    return {"copy":copy.tolist(),"mse":err.tolist(),"rank":erank,"cost":costs}


def run(task,seed,steps,local_arm=None):
    raw,u,alternatives,ids=prepare(task)
    stem=f"choice-pixels-{local_arm}" if local_arm else "choice-pixels"
    out=HERE/f"{stem}-{task}-{seed}-{steps}.json"
    results={"train":ids[:64].tolist(),"test":ids[64:96].tolist(),"plans":ids[96:].tolist(),"runs":{}}
    if out.exists():
        saved=json.loads(out.read_bytes())
        assert all(saved[k]==results[k] for k in ("train","test","plans"))
        results=saved
    for arm in ([local_arm] if local_arm else ("one","crossing","two","any_violation")):
        if arm in results["runs"]:
            continue
        torch.manual_seed(seed)
        motion=arm if arm in ("live","zero_head","frozen","residual","native") else None
        m=new_model(u.shape[-1],motion)
        sig=SIGReg()
        initial=m.encoder.encoder.layer[0].attention.attention.query.weight.detach().clone()
        opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
        sampler=torch.Generator().manual_seed(seed+315)
        active=[]
        tick=time.perf_counter()
        for step in range(steps):
            batch=torch.randperm(64,generator=sampler)[:8]
            t=torch.randint(3,(8,1),generator=sampler)+torch.arange(4)
            m.train()
            torch.manual_seed(seed*1009+step)
            enc=m.encode({"pixels":images(raw[batch[:,None],t]),"action":u[batch[:,None],t[:,:3]]})
            emb,a=enc["emb"],enc["act_emb"]
            pred=m.predict(emb[:,:3],a)
            loss=(pred-emb[:,1:]).square().mean()+.09*sig(emb.transpose(0,1))
            mid=pred[:,1]
            m.predictor.eval()
            m.pred_proj.eval()
            if arm in ("segment","shuffle","size","goals","goals_shuffle","quartic"):
                from segment_supervision import segment_loss
                successor=m.predict(torch.cat([emb[:,:2],mid[:,None]],1),a)[:,-1]
                loss=loss+segment_loss(successor,emb[:,3],emb[:,2],arm)
            elif arm=="two":
                successor=m.predict(torch.cat([emb[:,:2],mid[:,None]],1),a)[:,-1]
                loss=loss+(successor-emb[:,3]).square().mean()
            elif arm!="one" and motion is None:
                alternative=a[:,2:3].roll(1,0)
                if local_arm:
                    actual=u[batch,t[:,2]]
                    controls=actual.detach().repeat(2,1).requires_grad_()
                    prefix=a[:,:2].detach().repeat(2,1,1)
                    context=torch.cat([emb[:,:3],torch.cat([emb[:,:2],mid[:,None]],1)]).detach()
                    ac=torch.cat([prefix,m.action_encoder(controls[:,None])],1)
                    endpoint=m.predict(context,ac)[:,-1]
                    square=(endpoint-emb[:,3].detach().repeat(2,1)).square().mean(-1)
                    grad,=torch.autograd.grad(square.sum(),controls)
                    ga,gb=F.normalize(grad,dim=1,eps=1e-15).chunk(2)
                    direction=F.normalize(ga-gb,dim=1,eps=1e-12) if arm=="opposed" else -gb
                    with torch.no_grad():
                        radii=torch.tensor([.25,.0625,.015625,.00390625,.0009765625])
                        bank=u[:64]
                        candidates=(actual[None]+radii[:,None,None]*np.sqrt(actual.shape[-1])*direction).clamp(bank.amin((0,1)),bank.amax((0,1)))
                        proposals=candidates.repeat(1,2,1).flatten(0,1)
                        ac=torch.cat([prefix.repeat(len(radii),1,1),m.action_encoder(proposals[:,None])],1)
                        out_z=m.predict(context.repeat(len(radii),1,1),ac)[:,-1].reshape(len(radii),2,len(a),-1)
                        change=(out_z-emb[None,None,:,3]).square().mean(-1)-square.detach().reshape(2,len(a))
                        admissible=(change[:,0]>0)&(change[:,1]<0)
                        first=admissible.long().argmax(0)
                        candidate=torch.where(admissible.any(0)[:,None],candidates[first,torch.arange(len(a))],actual)
                        alternative=m.action_encoder(candidate[:,None])
                def distance(state):
                    ctx=torch.cat([emb[:,:2],state[:,None]],1).repeat_interleave(2,0)
                    other=torch.cat([a[:,:2],alternative],1)
                    act=torch.stack([a,other],1).flatten(0,1)
                    left,right=m.predict(ctx,act)[:,-1].reshape(len(a),2,-1).unbind(1)
                    return (F.normalize(right-left,dim=1,eps=1e-8)*((right+left)/2-emb[:,3])).sum(1)
                with torch.no_grad():
                    clean=distance(emb[:,2])
                predicted=distance(mid)
                gate=(clean>0) if arm!="any_violation" else torch.ones_like(clean,dtype=torch.bool)
                active.append(int((gate&(predicted<0)).sum()))
                aux=((-predicted).clamp_min(0).square()*gate).mean()
                g,=torch.autograd.grad(aux,mid,retain_graph=True)
                direct=(mid.detach()-emb[:,2].detach())*(2/pred.numel())
                loss=loss+(mid*(g.detach()*(direct.norm()/g.norm().clamp_min(1e-20)))).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==0 or (step+1)%16==0:
                print(task,arm,step+1,round(time.perf_counter()-tick,1),flush=True)
        delta=float((m.encoder.encoder.layer[0].attention.attention.query.weight.detach()-initial).abs().max())
        assert delta>0
        measured=evaluate(m,raw,u,alternatives)
        measured.update(encoder_change=delta,active_per_batch=active,seconds=time.perf_counter()-tick)
        results["runs"][arm]=measured
        temp=out.with_suffix(".tmp")
        temp.write_text(json.dumps(results,allow_nan=False))
        temp.replace(out)


if __name__=="__main__":
    torch.set_num_threads(4)
    local_arm=sys.argv[4] if len(sys.argv)>4 else None
    assert local_arm in (None,"opposed","steepest","segment","shuffle","size","goals","goals_shuffle","quartic","live","zero_head","frozen","residual","native")
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),local_arm)
