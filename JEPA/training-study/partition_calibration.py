"""Test whether a duration approximation adds usable direction after ordinary factual calibration."""
import json
import sys
import torch
from method_pilot import HERE,SEEDS
from trace_offset import assemble,test_sets
from partition_native import divided_middle,effects
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    m,x,u,ids,*_=assemble(task)
    sets=test_sets(task,set(ids))
    def design(h,cmd):
        p=m.predict(h,m.action_encoder(cmd[:,:2]))[:,-1]
        splits=(divided_middle(m,h,cmd,2)+divided_middle(m,h,cmd,3))/2
        bases=torch.stack((p-h[:,1],h[:,1]-h[:,0],splits-p),-1)
        return p,bases.double()
    def coefficients(X,r):
        return torch.linalg.lstsq(X.flatten(0,1),r.flatten()[:,None],driver="gelsd").solution[:,0]
    p,basis=design(x[:,:2],u)
    residual=(x[:,2]-p).double()
    cache={}
    for tag,(groups,pre,prefix,acts,y,dist) in sets.items():
        n,k=acts.shape[:2]
        cmd=torch.cat((prefix[:,None].expand(n,k,2,-1),acts[:,:,None]),2)
        start,b=design(pre[:,:2],prefix)
        cache[tag]=(pre,prefix,y,dist,cmd,start,b)
    packs=torch.arange(len(ids)*3).reshape(-1,3)
    out={"ids":{tag:case[0] for tag,case in sets.items()},"seeds":{}}
    for seed in SEEDS:
        fit=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))[:80]
        tr=packs[fit].flatten()
        row={"train":ids[fit].tolist(),"arms":{}}
        for mode in ("native","velocity","partition","wrong"):
            X=basis[tr].clone()
            if mode=="wrong":
                X[:,:,2]=X[:,:,2].reshape(80,3,-1).roll(1,0).reshape(len(tr),-1)
            if mode=="velocity":
                w=coefficients(X[:,:,:2],residual[tr])
            elif mode=="native":
                w=X.new_zeros(3)
            else:
                w=coefficients(X,residual[tr])
            rec={"coefficients":w.tolist()}
            for tag,(pre,prefix,y,dist,cmd,start,b) in cache.items():
                use=b.clone()
                if mode=="wrong":
                    use[:,:,2]=use[:,:,2].roll(1,0)
                mid=start+(use[:,:,:len(w)]@w).float()
                pred=effects(m,pre[:,:2],mid,cmd).double()
                cost=(pred[:,:,None]-y.double()[:,None]).square().mean(-1)
                score=pair_metrics(cost.numpy(),dist)
                score["middle_mse"]=(mid-pre[:,2]).square().mean(-1).tolist()
                score["end_mse"]=(pred-y.double()).square().mean((1,2)).tolist()
                rec[tag]=score
            row["arms"][mode]=rec
        out["seeds"][str(seed)]=row
    (HERE/f"partition-cal-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
