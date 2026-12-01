"""Matched three-seed test of order supervision on the deployed final prediction layer."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from order_train import Corrected,order_scores
from order_loss import routed_targets
from motion_train import measure


def run(task):
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    base=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=base.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    cmds=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    def features(h,c):
        out=[]
        for p,a in zip(h.split(48),c.split(48)):
            hidden=base.predictor(p,base.action_encoder(a))
            vec=base.pred_proj.net[:-1](hidden.flatten(0,1))
            out.append(vec.reshape(len(p),p.shape[1],-1))
        return torch.cat(out)
    factual=features(x[:,:3],cmds)
    def pair(raw):
        first=head(features(x[:,:2],raw[:,:2])[:,-1:])
        return features(torch.cat([x[:,:2],first],1),raw)[:,-1]
    ab,ba=pair(cmds),pair(cmds[:,[0,2,1]])
    held=panel(task,HERE/f"fresh-{task}.npz")
    datasets={}
    for tag,name in (("primary","choice-branches"),("repeat","segment-validation-branches")):
        path=HERE/f"{name}-{task}.npz"
        if path.exists():
            with np.load(path) as f:
                datasets[tag]=dict(f)
            assert not set(datasets[tag]["ids"])&set(ids)
    wrapper=Corrected(base,None,"native")
    pack={"train":ids.tolist(),"test":{k:v["ids"].tolist() for k,v in datasets.items()},"arms":{}}
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed+315)
        batches=[]
        for _ in range(48):
            episode=torch.randperm(len(ids),generator=rng)[:16]
            batches.append(3*episode+torch.randint(3,(16,),generator=rng))
        for mode in ("two","odd","raw","factual","wrong"):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                pred=head(factual[ix])
                loss=(pred-x[ix,1:]).square().mean()+routed_targets(head(ab[ix]),head(ba[ix]),x[ix],cmds[ix],mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            head.requires_grad_(False)
            row={"order":{}}
            for tag,data in datasets.items():
                probe=order_scores(base,wrapper,"native",data,tag,task)
                row["order"][tag]=probe["scores"]["rollout"]
            row["general"]=measure(wrapper,datasets["primary"],held,task)
            pack["arms"].setdefault(mode,{})[str(seed)]=row
    (HERE/f"order-head-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
