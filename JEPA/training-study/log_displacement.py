"""Displacement readouts on pretrained representations, tested at never fitted reset states."""
import json
import sys
import numpy as np
import torch
from episodic_displacement import cost,hidden,probe,readouts,rollout,solve
from method_pilot import HERE,ROOT,model_for,panel,SEEDS
from motion_train import choose
from trace_offset import test_sets
from transition_plans import plans


def views(task,ids):
    tests=test_sets(task,set(ids))
    pack,indices,groups,alternatives=plans(task)
    chosen=~np.isin(groups,ids)
    indices=np.asarray(indices)[chosen]
    groups=np.asarray(groups)[chosen].tolist()
    commands=torch.tensor((alternatives[chosen]-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(indices),6,5,-1)
    s=torch.from_numpy(pack["start"][indices]).reshape(-1,1,192)
    g=torch.from_numpy(pack["goal"][indices]).reshape(-1,1,192)
    truth=json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
    assert list(np.array(truth["groups"])[chosen])==groups and not set(groups)&set(ids)
    return tests,(s,g,commands,groups,np.array(truth["success"])[chosen],np.array(truth["error"])[chosen])


@torch.no_grad()
def test(model,predict,tests,plan):
    result={}
    for k,(groups,h,u,a,y,dist) in tests.items():
        n,l=a.shape[:2]
        cmds=model.action_encoder(torch.cat((u[:,None].expand(n,l,2,-1),a[:,:,None]),2).flatten(0,1))
        q=rollout(predict,h[:,:2].repeat_interleave(l,0),cmds)[:,-1].reshape_as(y)
        result[k]=probe(q,y,dist)
    s,g,u,_,ok,error=plan
    q=rollout(predict,s.repeat_interleave(6,0),model.action_encoder(u.flatten(0,1)))[:,-1].reshape(len(s),6,-1)
    c=cost(q,g)[:,:,0].numpy()
    result["plan"]={"success":choose(c,ok)[0].tolist(),"distance":choose(c,error)[0].tolist()}
    return result


@torch.no_grad()
def run(task):
    source=[panel(task,ROOT/v/task/"observations.npz") for v in ("prospective","timing","replication")]
    z,u=(torch.cat([p[j] for p in source]) for j in (0,1))
    ids=np.concatenate([p[2] for p in source])
    assert len(ids)==len(set(ids))
    model=model_for(task,u.shape[-1]//5).eval()
    tests,plan=views(task,ids)
    out={"ids":{k:v[0] for k,v in tests.items()},"plans":plan[3],"splits":{},"native":test(model,model.predict,tests,plan)}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(len(ids))
        tr,cal=order[:80],order[80:]
        morph=readouts(model,z[tr],u[tr])
        feats,bias=[],[]
        for j in range(3):
            h=z[tr,j:j+3]
            a=model.action_encoder(u[tr,j:j+3])
            f=hidden(model,h,a)
            feats.append(f)
            bias.append(z[tr,j+1:j+4]-model.pred_proj.net[-1](f))
        w,b=solve(torch.cat(feats),torch.cat(bias))
        def ordinary(h,a):
            f=hidden(model,h,a)
            return model.pred_proj.net[-1](f)+f@w+b
        morph["ordinary"]=ordinary
        row={"train":ids[tr].tolist(),"cal":ids[cal].tolist(),"arms":{}}
        # Validation uses one actual future per training episode, never branched test labels.
        zc,ac=z[cal],model.action_encoder(u[cal])
        for mode in ("motion","endpoint","wrong","ordinary"):
            raw=morph[mode]
            best=None
            for scale in (0.,.0625,.25,.5,1.):
                def combined(h,a):
                    return model.predict(h,a).lerp(raw(h,a),scale)
                est=rollout(combined,zc[:,:1],ac)[:,1:]
                err=float((est-zc[:,1:]).square().mean())
                if best is None or err<best[0]:
                    best=err,scale
            scale=best[1]
            pred=model.predict if scale==0 else combined
            row["arms"][mode]={"scale":scale,"cal_mse":best[0],"test":test(model,pred,tests,plan)}
        out["splits"][str(seed)]=row
    (HERE/f"log-displacement-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
