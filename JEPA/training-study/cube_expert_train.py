"""Paired adaptation using only recorded consecutive Cube controls and observations."""
import argparse
import json
import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE,model_for
from cube_block_score import squared_dist

ARMS=("endpoint","extra_endpoint","linear_prefix","real_prefix")
STEPS=96


def data():
    chunks={k:[] for k in ("ids","z","xyz","goal","success","controls","rows")}
    for b in range(0,512,32):
        with np.load(HERE/f"cube-expert-clips-{b}-{b+32}.npz") as f:
            for k in chunks:
                chunks[k].append(f[k])
    d={k:np.concatenate(v) for k,v in chunks.items()}
    np.testing.assert_array_equal(d["ids"],np.arange(512))
    assert np.isfinite(d["controls"]).all()
    return d


def position_readout(d):
    # The physical readout is fitted on image codes only; test episodes do not enter.
    x=d["z"][:256,::10].reshape(-1,192).astype(float)
    y=d["xyz"][:256,::10].reshape(-1,3)
    center=y.mean(0)
    dist=squared_dist(x,x)
    scale=np.median(dist)
    val=d["z"][256:320,::5].reshape(-1,192).astype(float)
    truth=d["xyz"][256:320,::5].reshape(-1,3)
    options=[]
    for width in (.5,1.,2.):
        kernel=np.exp(-dist/(scale*width))
        for ridge in (.0001,.001,.01):
            w=np.linalg.solve(kernel+np.eye(len(x))*ridge,y-center)
            def decode(z,w=w,width=width):
                inp=np.asarray(z).reshape(-1,192).astype(float)
                mapped=np.exp(-squared_dist(inp,x)/(scale*width))@w+center
                return mapped.reshape(*z.shape[:-1],3)
            options.append((np.mean((decode(val)-truth)**2),width,ridge,decode))
    return min(options,key=lambda v:v[0])[-1]


def window(z,u,ii,t):
    hh=t[:,None]+torch.tensor([-10,-5,0])
    history=z[ii[:,None],hh]
    full=u[ii[:,None],t[:,None]+torch.arange(-10,5)].reshape(len(t),3,-1)
    targets=z[ii[:,None],hh+5]
    return history,full,targets


def prefix(model,h,full,k,clock):
    # Use precisely k logged actions for the last token. No replacement commands.
    ac=model.action_encoder
    w=ac.patch_embed.weight[:,:,0]
    count=k*(full.shape[-1]//5)
    token=F.linear(full[:,-1,:count],w[:,:count],ac.patch_embed.bias)
    encoded=ac.embed(token+(1-k/5)*clock)
    cond=torch.cat((ac(full[:,:2]),encoded[:,None]),dim=1)
    end=model.predict(h,cond)[:,-1]
    return h[:,-1]+(k/5)*(end-h[:,-1])


def run(seed,event=False,goal_cost=False,paired=False,execution_weights=False):
    d=data()
    z=torch.from_numpy(d["z"])
    u=torch.from_numpy(d["controls"])
    decode=position_readout(d) if not (goal_cost or paired or execution_weights) else None
    if event:
        from cube_expert_entry_score import event_data,evaluate_event
        entry=event_data()
    test=torch.arange(320,512)
    t=torch.full_like(test,10)
    h,full,_=window(z,u,test,t)
    target_ticks=[11,12,13,14,15,20,25]
    truth=d["xyz"][320:,target_ticks]
    goals=d["goal"][320:,target_ticks]
    success=d["success"][320:,target_ticks]
    observed=d["z"][320:,target_ticks]
    displacement=truth-d["xyz"][320:,10:11]
    read_start=decode(h[:,-1:].numpy()) if decode is not None else None
    def scores(pred):
        prediction=decode(pred)
        return dict(latent_mse=((pred-observed)**2).mean(-1).tolist(),
            displacement_mm=(1000*np.linalg.norm(prediction-read_start-displacement,axis=-1)).tolist(),
            absolute_mm=(1000*np.linalg.norm(prediction-truth,axis=-1)).tolist(),
            wrong_success=((np.linalg.norm(prediction-goals,axis=-1)<=.04)!=success).astype(int).tolist())
    document=dict(seed=seed,steps=STEPS,test_ids=d["ids"][320:].tolist(),target_ticks=target_ticks,
        generating_indices=d["rows"][320:].tolist(),truth_success=success.astype(int).tolist(),
        movement_mm=(1000*np.linalg.norm(displacement,axis=-1)).tolist(),observed=scores(observed) if decode else None,arms={})
    for arm in ARMS:
        model=model_for("cube",u.shape[-1]).eval().requires_grad_(False)
        model.action_encoder.requires_grad_(True)
        model.pred_proj.net[-1].requires_grad_(True)
        clock=torch.nn.Parameter(torch.zeros(model.action_encoder.patch_embed.out_channels))
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+[clock],lr=5e-5,weight_decay=.001)
        gen=torch.Generator().manual_seed(seed)
        @torch.no_grad()
        def evaluate():
            if execution_weights:
                return None
            if paired:
                from cube_expert_pair_cost import score
                return score(model)
            if goal_cost:
                from cube_expert_goal_cost import measured_goal_cost
                return measured_goal_cost(model,d)
            result=[prefix(model,h,full,k,clock) for k in range(1,5)]
            ac=model.action_encoder(u[test].reshape(len(test),5,-1))
            history=h
            for j in range(3):
                p=model.predict(history,ac[:,j:j+3])[:,-1]
                result.append(p)
                history=torch.cat((history[:,1:],p[:,None]),1)
            check=prefix(model,h,full,5,clock)
            torch.testing.assert_close(check,result[4],atol=1e-5,rtol=1e-5)
            return scores(torch.stack(result,dim=1).numpy())
        if arm=="endpoint":
            document["native"]=evaluate_event(model,clock,entry,decode) if event else evaluate()
        for step in range(STEPS):
            ii=torch.randint(256,(24,),generator=gen)
            tick=torch.randint(10,21,(24,),generator=gen)
            k=int(torch.randint(1,5,(1,),generator=gen))
            history,raw,ends=window(z,u,ii,tick)
            end=model.predict(history,model.action_encoder(raw))
            loss=(end-ends).square().mean()
            if arm=="extra_endpoint":
                other,actions,labels=window(z,u,ii,10+(tick-10+k)%11)
                extra=model.predict(other,model.action_encoder(actions))[:,-1]
                loss=loss+(extra-labels[:,-1]).square().mean()
            elif arm in ("real_prefix","linear_prefix"):
                p=prefix(model,history,raw,k,clock)
                y=z[ii,tick+k] if arm=="real_prefix" else history[:,-1]+(k/5)*(ends[:,-1]-history[:,-1])
                loss=loss+(p-y).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for group in opt.param_groups for p in group["params"]],1.)
            opt.step()
        document["arms"][arm]=evaluate_event(model,clock,entry,decode) if event else evaluate()
        if execution_weights:
            torch.save({k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},
                       HERE/f"fork-adaptation-{seed}-{arm}.pt")
        print("finished",seed,arm,flush=True)
    if execution_weights:
        return
    if event or goal_cost or paired:
        document={key:document[key] for key in ("seed","steps","native","arms")}
    stem="nearby-score" if paired else "goal-cost" if goal_cost else "entry-model" if event else "train"
    (HERE/f"cube-expert-{stem}-{seed}.json").write_text(json.dumps(document,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int)
    tests=p.add_mutually_exclusive_group()
    tests.add_argument("--event",action="store_true")
    tests.add_argument("--goal-cost",action="store_true")
    tests.add_argument("--paired",action="store_true")
    tests.add_argument("--execution-weights",action="store_true")
    args=p.parse_args();torch.set_num_threads(2);run(args.seed,args.event,args.goal_cost,args.paired,args.execution_weights)
