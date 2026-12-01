"""Transport the change in action comparisons using identical probe actions at two starts."""
import json
import torch
import numpy as np
from fork_switch_fit import rollout
from method_pilot import HERE, SEEDS, model_for
from single_center import data
from witness_switch import pair_metrics


@torch.inference_mode()
def evaluate(model,bank,test,source_indices,label_counts):
    source_ids,_,source_z,source_y,source_actions,_,source_p=bank
    ids,dist,z,y,actions,_,p=test
    assert set(source_ids[source_indices]).isdisjoint(ids)
    source_residual=(source_y-source_p)[source_indices]
    source_z=source_z[source_indices,0]
    d=torch.cdist(z[:,0],source_z)
    neighbors=d.topk(8,largest=False).indices
    # Forecast the *same* query commands on each source history.
    n,k=p.shape[:2]
    u=actions.reshape(n,k,5,-1).float()
    directions=[]
    for j in range(neighbors.shape[1]):
        s=source_z[neighbors[:,j]][:,None].expand(-1,k,-1).float()
        probes=[]
        for h, cmd in zip(s.split(10),u.split(10)):
            probes.append(rollout(model,h,cmd)[1])
        probe=torch.cat(probes).double()
        directions.append(probe-probe.mean(1,keepdim=True))
    basis=torch.stack(directions,1)
    target=p-p.mean(1,keepdim=True)
    base=(p[:,:,None]-y[:,None]).square().mean(-1)
    out={"ids":ids.tolist(),"source_ids":source_ids[source_indices].tolist(),"native":pair_metrics(base.numpy(),dist),"splits":{}}
    for count in label_counts:
        for seed in SEEDS if count==1 else [0]:
            if count==1:
                ix=torch.randint(source_residual.shape[1],(len(source_indices),),generator=torch.Generator().manual_seed(seed))
                correction=source_residual[torch.arange(len(ix)),ix]
            else:
                correction=source_residual.mean(1)
            r=correction[neighbors]
            # The exact change of the squared-distance gap is a dot product with a predicted action difference.
            propagated=2*(basis*r[:,:,None]).mean(-1)
            direct=2*(target[:,None]*r[:,:,None]).mean(-1)
            for near in (1,8):
                row={}
                for mode,bias in (("direct",direct),("transport",propagated),("wrong_probe",propagated.roll(1,2))):
                    c=base+bias[:,:near].mean(1)[:,:,None]
                    row[mode]=pair_metrics(c.numpy(),dist)
                out["splits"][f"{count}_{seed}_{near}"]=row
    return out


@torch.inference_mode()
def run():
    model=model_for("pusht",2).eval()
    bank=data(model)
    test=data(model,True)
    perm=np.random.default_rng(2112701).permutation(len(bank[0]))
    original=tuple(v[perm[:60]] for v in bank)
    # Both panels share the same 100 source starts, including for the 8-neighbor arm.
    out={"original":evaluate(model,bank,original,perm[85:],(1,8)),
         "new_plans":evaluate(model,bank,test,perm[85:],(1,8))}
    (HERE/"transport-center-pusht.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
