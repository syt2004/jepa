"""Vary commands following verified native termination; compare to a verified failed plan."""
import sys
import numpy as np
import torch

from alias_start import OUT, dump, load
from loss import forecast
from optimizer_memory import ROOT
from prospective import model_for


def run(task):
    torch.set_num_threads(1)
    folder = ROOT/"factual-support"/task
    meta = load(ROOT/"first-hit"/task/"paths-natural.json")
    with np.load(folder/"observations.npz") as z:
        pack = dict(z)
    actual = np.load(folder/"cem-actions.npy")
    model = model_for(task,len(pack["sd"])).requires_grad_(False)
    actions = pack["actions"]
    groups = pack["eps"]//101 if task=="pusht" else pack["eps"]
    rows = []
    for q,r in enumerate(meta):
        assert r["episode"]==pack["eps"][q] and r["q"]==q
        k = r["before"]["first"]
        assert 1<=k<=25
        ix = np.random.default_rng(761093+q).choice(np.flatnonzero(groups!=groups[q]),7,replace=False)
        pair = np.repeat(actions[q:q+1],8,axis=0)
        pair[1:,k:] = actions[ix,k:]
        np.testing.assert_equal(pair[:,:k],np.broadcast_to(actions[q,:k],pair[:,:k].shape))
        raw = np.concatenate([pair,actual[q:q+1]])
        u = torch.tensor((raw-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(9,5,-1).requires_grad_()
        h = torch.from_numpy(pack["start"][q]).reshape(1,1,-1).expand(9,1,-1)
        cost = (forecast(model,h,u)-torch.from_numpy(pack["goal"][q]).reshape(1,-1)).square().sum(-1)
        grad = torch.autograd.grad(cost.sum(),u)[0].reshape(raw.shape)[:8,:k].flatten(1).double()
        norm = grad.norm(dim=1)
        cosine = (grad@grad.T)/(norm[:,None]*norm[None,:]).clamp_min(1e-30)
        keep = torch.triu((norm[:,None]>1e-7)&(norm[None,:]>1e-7),1)
        c = cost.detach().numpy().astype(float)
        tol = 1e-4*max(1.,max(c))
        different = not np.all(pair==pair[0])
        spread = np.ptp(c[:8])
        if not different:
            assert spread<=tol
        mn = float(cosine[keep].min()) if keep.any() else None
        row = dict(q=q,episode=r["episode"],hit=k,search_hit=r["after"]["first"],donors=ix.tolist(),
                   different=different,costs=c.tolist(),prefix_min_cos=mn,
                   spread=bool(spread>tol),
                   cross=bool(min(c[:8])+tol<c[-1]<max(c[:8])-tol),
                   cross_single=bool((c[0]-c[-1])*(c[1]-c[-1])<0 and min(abs(c[:2]-c[-1]))>tol))
        row["prefix_original_single_cos"]=float(cosine[0,1]) if keep[0,1] else None
        row["prefix_pair_count"]=int(keep.sum())
        row["prefix_opposed_pairs"]=int((cosine[keep]<0).sum())
        rows.append(row)
    dest=OUT/f"{task}-suffix.json"
    if dest.exists():
        for previous,current in zip(load(dest),rows,strict=True):
            assert all(current[k]==v for k,v in previous.items())
    dump(dest,rows)


if __name__=="__main__":
    run(sys.argv[1])
