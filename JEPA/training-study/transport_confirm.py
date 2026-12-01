"""Fixed confirmation: rank 8 from 24 probes, same two transitions per episode.

Primary is equal remaining one-step MSE on 48 separate episodes per task.
Secondary controls have the same removable energy on each transition and use
state PCA, prediction-error PCA, mean local subspace or an unrelated episode.
"""
import json
import numpy as np
import torch
from transport_audit import HERE,ROOT,TASKS,model_for,measure,local_basis
from innovation_horizon import FIELD,transform,readout


def controls(task,m,probes):
    with np.load(ROOT/"prospective"/task/"observations.npz") as p:
        z=torch.from_numpy(p["anchors"])
        u=torch.tensor((p["actions"]-p["mean"])/p["sd"],dtype=torch.float32).reshape(len(z),5,-1)
    ac=m.action_encoder(u).detach()
    error=[]
    bases=[]
    for j in (2,3):
        est=m.predict(z[:,j-2:j],ac[:,j-2:j])[:,-1]
        error.append(z[:,j]-est)
        def advance(x):
            return m.predict(torch.cat([z[:,j-2:j],x[:,None]],1),ac[:,j-2:j+1])[:,-1]
        bases.append(local_basis(advance,z[:,j],probes).transpose(1,2))
    def pca(x):
        return torch.linalg.svd(x-x.mean(0),full_matrices=False)[2][:8].T
    global_basis=torch.cat(bases).flatten(0,1)
    return {"state_pca":pca(z.flatten(0,1)),"error_pca":pca(torch.cat(error)),
            "global_reader":torch.linalg.svd(global_basis,full_matrices=False)[2][:8].T,
            "random":torch.linalg.qr(probes[:8].T).Q}


def run(task):
    with np.load(HERE/f"fresh-{task}.npz") as p:
        z=torch.from_numpy(p["anchors"])
        n=len(z)
        u=torch.tensor((p["actions"]-p["mean"])/p["sd"],dtype=torch.float32).reshape(n,5,-1)
        physical=transform(task,p[FIELD[task]][2*n:8*n].reshape(n,6,-1))
        ids=p["eps"].copy()
    if task=="pusht":
        ids//=101
    for s in ("prospective","timing","replication"):
        with np.load(ROOT/s/task/"observations.npz") as p:
            assert not set(ids).intersection(p["eps"]//101 if task=="pusht" else p["eps"])
    assert len(set(ids))==n==48
    w,b,scale,_=readout(task,set(ids))
    m=model_for(task,u.shape[-1]//5).requires_grad_(False)
    probes=torch.randn(24,192,generator=torch.Generator().manual_seed(711903))
    ctrl=controls(task,m,probes)
    rows=measure(m,z,u,physical,probes,*map(torch.from_numpy,(w,b,scale)),controls=ctrl)
    rng=np.random.default_rng(991731)
    boot=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),8000)])
    def sums(k):return boot@np.array(rows[k])
    def ci(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    def gain(a,b):return ci(1-sums(a)/sums(b))
    stats={"equal_mse":gain("eq_read","eq_other"),"equal_length":gain("read_removed","other_removed"),
        "physical_equal_mse":gain("phys_eq_read","phys_eq_other"),
        "physical_equal_length":gain("phys_read_removed","phys_other_removed"),
        "input_share":ci(sums("input_share")/n),"common_fraction":ci(sums("common_fraction")/n)}
    for key in ["foreign",*ctrl]:
        stats["local_over_"+key]=gain("local_high",key+"_high")
    (HERE/f"confirm-{task}.json").write_text(json.dumps(dict(groups=ids.tolist(),stats=stats,rows=rows)))
    print(task,stats,flush=True)


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    for task in sys.argv[1:] or TASKS:
        run(task)
