"""Probe timing from a single original five-action forecast, with physical labels."""
import json
import numpy as np
from cube_block_score import HERE, squared_dist, cross


def fit_probe(parts, y, ids):
    train, valid, test = ids<96, (ids>=96)&(ids<144), ids>=144
    distances = []
    for part in parts:
        a = part.astype(float)
        dist = squared_dist(a,a[train])
        distances.append(dist/max(np.median(dist[train]),1e-10))
    dist = np.mean(distances,axis=0)
    center = y[train].mean(0)
    best = None
    for width in (.5,1.,2.):
        k = np.exp(-dist/width)
        for ridge in (.001,.01,.1,1.):
            w = np.linalg.solve(k[train]+ridge*np.eye(train.sum()),y[train]-center)
            out = center+k@w
            loss = np.abs(out[valid]-y[valid]).mean()
            if best is None or loss < best[0]:
                best = (loss,width,ridge,out[test])
    return best[3], dict(width=best[1],ridge=best[2])


def main():
    parts={k:[] for k in ("ids","paths","z","pred")}
    for b in range(0,288,48):
        with np.load(HERE/f"cube-block-timing-{b}-{b+48}.npz") as data:
            for k in parts:
                parts[k].append(data[k])
    d={k:np.concatenate(v) for k,v in parts.items()}
    ids=d["ids"]
    xyz=d["paths"][:,5:]
    delta=xyz[:,-1]-xyz[:,0]
    target=np.einsum("ntk,nk->nt",xyz-xyz[:,:1],delta)/(delta**2).sum(1)[:,None]
    y=target[:,1:5]
    z=d["z"]
    history=[z[:,5],z[:,5]-z[:,0]]
    # Both historical embeddings and every forecast input are available by block start.
    conditions=dict(history=history,native=history+[d["pred"][:,-1]-z[:,5]],
        true_end=history+[z[:,10]-z[:,5]],
        true_middle=history+[z[:,7]-z[:,5]])
    test=ids>=144
    methods={"uniform_speed":np.tile(np.arange(1,5)/5,(test.sum(),1))}
    settings={}
    for name,parts in conditions.items():
        methods[name],settings[name]=fit_probe(parts,y,ids)
    errors={name:abs(pred-y[test]).mean(1) for name,pred in methods.items()}
    draws=np.random.default_rng(81361).integers(test.sum(),size=(5000,test.sum()))
    def interval(arr):
        return [float(arr.mean()),*np.quantile(arr[draws].mean(1),[.025,.975]).tolist()]
    truth=cross(target[test])
    def stats(p):
        ticks=cross(np.column_stack((np.zeros(len(p)),p,np.ones(len(p)))))
        early=truth<=2
        return dict(wrong_tick=int((ticks!=truth).sum()),early_correct=int((ticks[early]<=2).sum()),
            late_correct=int((ticks[~early]>2).sum()),wrong_binary=int(((ticks<=2)!=early).sum()))
    out=dict(n=int(test.sum()),n_early=int((truth<=2).sum()),settings=settings,
        shape_mae={k:interval(v) for k,v in errors.items()},half_tick={k:stats(v) for k,v in methods.items()},
        differences={f"{a}_minus_{b}":interval(errors[a]-errors[b]) for a,b in
        [("native","history"),("native","uniform_speed"),("native","true_middle"),("true_middle","history"),("native","true_end")]})
    (HERE/"cube-same-origin-results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
