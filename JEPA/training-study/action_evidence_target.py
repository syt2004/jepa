"""Test whether preserving evidence on the target side of factual prediction helps action choice."""
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from action_plane_summary import summarize
from goal_log_odds import rollout
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics
from module import SIGReg


def target_term(p,y,q,mode):
    # d points from the rival prediction to the factual one. The gradient w.r.t.
    # y of the factual-versus-rival squared-distance margin is exactly 2*(p-q).
    residual=(y-p).detach()
    d=normalize((p-q).detach(),dim=-1,eps=1e-10)
    signed=(residual*d).sum(-1,keepdim=True)
    removed=signed.relu()*d
    if mode=="ordinary":
        removed=removed*0
    elif mode=="stop":
        removed=residual
    elif mode=="other":
        removed=signed.relu()*d.roll(1,0)
    elif mode=="scale":
        keep=(residual-removed).norm(dim=-1,keepdim=True)/residual.norm(dim=-1,keepdim=True).clamp_min(1e-10)
        removed=residual*(1-keep)
    elif mode!="evidence":
        raise ValueError(mode)
    # The predictor receives ordinary regression gradients. All modifications are
    # confined to this target occurrence; the context and SIGReg paths stay live.
    loss=(p-y).square().mean()-2*(removed*(y-y.detach())).mean()
    return loss


def predictions(m,z,u):
    a=m.action_encoder(u)
    pred=m.predict(z[:,:3],a)
    open_history=torch.cat((z[:,:2],pred[:,1:2]),1)
    open_pred=m.predict(open_history,a)[:,-1]
    with torch.no_grad():
        # Preserve the history and change only the current command at each step.
        rival=[]
        for j in range(3):
            alt=a[:,:j+1].clone()
            alt[:,j]=alt[:,j].roll(1,0)
            rival.append(m.predict(z[:,:j+1],alt)[:,-1])
        open_alt=m.predict(open_history,alt)[:,-1]
    return pred,open_pred,torch.stack(rival,1),open_alt


@torch.no_grad()
def assess(m,test,T):
    _,h,prev,actions,y,physical=test
    p=rollout(m,h@T,prev,actions)
    z=y@T
    def score(src):
        cost=(src.double()[:,:,None]-z.double()[:,None]).square().mean(-1)
        return pair_metrics(cost.numpy(),physical)
    # Rotate competitor identity around the full held menu. Each ordered
    # nonidentical index pair is tested once; identical predictions have no direction.
    useful=all_e=lost=total_margin=0.
    active=count=0
    for j in range(1,p.shape[1]):
        normal=p-p.roll(j,1)
        e=z-p
        v=(e*normalize(normal,dim=-1,eps=1e-10)).sum(-1)
        distinct=normal.norm(dim=-1)>1e-6
        active+=int(((v>0)&distinct).sum())
        count+=int(distinct.sum())
        useful+=float(v.relu().square()[distinct].sum())
        all_e+=float(e.square().sum(-1)[distinct].sum())
        bit=(e*normal).sum(-1)
        lost+=float((2*bit.relu())[distinct].sum())
        total_margin+=float((normal.square().sum(-1)+2*bit).abs()[distinct].sum())
    return {"rollout":score(p),"images":score(z),
            "margin":{"decreasing":active,"distinct":count,"projected_energy":useful/all_e,
                      "preventable_drop_vs_abs_margin":lost/total_margin}}


def run(task):
    parts=[panel(task,ROOT/tag/task/"observations.npz") for tag in ("timing","prospective","replication")]
    z,u=[torch.cat([part[j] for part in parts]) for j in (0,1)]
    ids=np.concatenate([part[2] for part in parts])
    tests=test_sets(task,set(ids))
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    head=m.pred_proj.net[-1]
    head.requires_grad_(True)
    original={k:v.detach().clone() for k,v in head.state_dict().items()}
    eye=torch.eye(z.shape[-1])
    reg=SIGReg(num_proj=128)
    pack={"tests":{k:v[0] for k,v in tests.items()},"train_ids":ids.tolist(),"baseline":{},"seeds":{}}
    scores={k:{} for k in tests}
    for name,test in tests.items():
        pack["baseline"][name]=assess(m,test,eye)["margin"]
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        fit=torch.randperm(len(z),generator=gen)[:80]
        batches=[(fit[torch.randperm(len(fit),generator=gen)[:16]],torch.randint(3,(16,1),generator=gen)+torch.arange(4)) for _ in range(24)]
        pack["seeds"][str(seed)]={"fit":ids[fit].tolist(),"arms":{}}
        for mode in ("ordinary","evidence","other","scale","stop"):
            T=torch.nn.Parameter(eye.clone())
            head.load_state_dict(original)
            opt=torch.optim.AdamW([{"params":[T],"lr":.0003,"weight_decay":0},
                                   {"params":head.parameters(),"lr":5e-5,"weight_decay":.001}])
            for j,(ix,t) in enumerate(batches):
                v=z[ix[:,None],t]@T
                cmd=u[ix[:,None],t[:,:3]]
                p,op,q,oq=predictions(m,v,cmd)
                torch.manual_seed(seed*97+j)
                loss=target_term(p,v[:,1:],q,mode)+target_term(op,v[:,-1],oq,mode)+.09*reg(v.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                opt.step()
            info={}
            for name,test in tests.items():
                got=assess(m,test,T.detach())
                info[name]=got["margin"]
                for kind in ("rollout","images"):
                    scores[name].setdefault(mode+"_"+kind,[]).append(got[kind])
            pack["seeds"][str(seed)]["arms"][mode]=info
        head.load_state_dict(original)
    pack["results"]={}
    for tag,rows in scores.items():
        pack["results"][tag]={kind:{arm:summarize(rows,arm+"_"+kind)["evidence_"+kind] for arm in
                                      ("ordinary","other","scale","stop")} for kind in ("rollout","images")}
    (HERE/f"action-evidence-target-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,pack["baseline"]["natural"],pack["results"]["natural"]["rollout"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
