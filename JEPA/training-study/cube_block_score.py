"""Held-out physical readouts and endpoint-controlled timing tests, one window per episode."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def squared_dist(a, b):
    return np.maximum((a*a).sum(1)[:,None] + (b*b).sum(1)[None,:] - 2*(a@b.T), 0)


def readout(z, xyz, ids):
    """Select a ridge readout on disjoint episodes, scoring five-tick displacements."""
    train, val = ids < 96, (ids >= 96) & (ids < 144)
    x = z[train, ::2].reshape(-1,z.shape[-1]).astype(float)
    y = xyz[train, ::2].reshape(-1,3)
    center = y.mean(0)
    distances = squared_dist(x,x)
    scale = np.median(distances)
    configs = []
    for width in (.5, 1., 2.):
        gram = np.exp(-distances / (width*scale))
        for ridge in (.0001, .001, .01, .1):
            weights = np.linalg.solve(gram + ridge*np.eye(len(x)), y-center)
            def apply(data, width=width, weights=weights):
                kernel = np.exp(-squared_dist(data.reshape(-1,x.shape[1]).astype(float), x)/(width*scale))
                return (kernel@weights + center).reshape(*data.shape[:-1],3)
            est = apply(z[val])
            residual = (est-est[:,0:1])-(xyz[val]-xyz[val,0:1])
            configs.append((float(np.mean(residual[:,1:]**2)), width, ridge, apply))
    mse,width,ridge,apply = min(configs, key=lambda item:item[0])
    return apply, dict(width=width,ridge=ridge,val_per_coordinate_rmse_mm=1000*mse**.5)


def cross(progress):
    high = progress >= .5
    return np.where(high.any(1),high.argmax(1),6)


def run():
    data = {k:[] for k in ("ids","paths","z","pred","counts","clips","origin")}
    for start in range(0,288,48):
        with np.load(HERE/f"cube-block-timing-{start}-{start+48}.npz") as f:
            for k in f.files:
                data[k].append(f[k])
            with np.load(HERE/f"cube-block-origin-{start}-{start+48}.npz") as g:
                np.testing.assert_array_equal(f["ids"],g["ids"])
                data["origin"].append(g["pred"])
    d = {k:np.concatenate(v) for k,v in data.items()}
    ids = d["ids"]
    assert np.array_equal(ids,np.unique(ids))
    obs = d["z"][:,5:]
    preds = np.concatenate((d["origin"][:,None],d["pred"]),1)
    paths = d["paths"][:,5:]
    actual, settings = readout(obs, paths, ids)
    adjusted, settings2 = readout(preds, paths, ids)
    mask = ids >= 144
    truth = paths[mask]
    net = truth[:,-1]-truth[:,0]
    length = np.linalg.norm(net,axis=1)
    def project(coords):
        return np.einsum("ntk,nk->nt",coords-coords[:,:1],net) / length[:,None]**2
    t = np.arange(6)/5
    gt = project(truth)
    truecross = cross(gt)
    def score(coords):
        p = project(coords)
        # Provide the true endpoints to every method for the shape-only comparison.
        bent = p - p[:, -1:] * t
        anchored = bent+t
        first = cross(p)
        calibrated_first = cross(anchored)
        err = ((coords[:,-1]-coords[:,0])-net)
        endpoint = np.linalg.norm(err,axis=1)
        absolute = np.linalg.norm(coords[:,-1]-truth[:,-1],axis=1)
        return dict(cross=first, misses=(first==6), signed_ticks=first-truecross,
            wrong=(first!=truecross),early=(first<=2), endpoint_mm=1000*endpoint,
            abs_endpoint_mm=1000*absolute,good=endpoint<=np.minimum(.01,.25*length),
            absolute_good=absolute<=.01, severe=(abs(first-truecross)>=2),
            shape_cross=calibrated_first, shape_wrong=calibrated_first!=truecross,
            shape_mae=np.abs(anchored[:,1:5]-gt[:,1:5]).mean(1),
            shape_pred=bent[:,1:5].mean(1), shape_truth=(gt-t)[:,1:5].mean(1))
    constant = score(truth[:,:1]+t[None,:,None]*net[:,None])
    # An exact half-way crossing for a straight line always occurs on tick 3.
    observed = score(actual(obs[mask]))
    forecast = score(actual(preds[mask]))
    refit = score(adjusted(preds[mask]))
    sets = dict(observed=observed,forecast=forecast,forecast_refit=refit,linear=constant)
    groups = dict(all=np.ones(mask.sum(),bool),first=ids[mask]<216,second=ids[mask]>=216,
        accurate_displacement=forecast["good"],accurate_absolute=forecast["absolute_good"],
        accurate_and_readable=forecast["good"] & ~observed["wrong"])
    result = dict(readout=settings,forecast_readout=settings2,
        candidate_windows=int(d["counts"][:,1].sum()),moving_windows=int(d["counts"][:,2].sum()),
        eligible_episode_counts=[len(ids[ids<96]),int(sum((ids>=96)&(ids<144))),int(mask.sum())],
        test_candidates=int(d["counts"][d["counts"][:,0]>=144,1].sum()),
        test_moving=int(d["counts"][d["counts"][:,0]>=144,2].sum()), groups={})
    rng = np.random.default_rng(56224)
    for label,g in groups.items():
        n = int(g.sum())
        if not n: continue
        draw = rng.integers(n,size=(5000,n))
        def interval(series):
            a = np.asarray(series[g],float)
            return [float(a.mean()),*np.quantile(a[draw].mean(1),[.025,.975]).tolist()]
        res = dict(n=n,true_cross_hist=np.bincount(truecross[g],minlength=7).tolist(),
            median_net_mm=float(1000*np.median(length[g])),methods={})
        for name,s in sets.items():
            early = truecross[g]<=2
            bal = None if early.all() or not early.any() else .5*(s["early"][g][early].mean()+(~s["early"][g][~early]).mean())
            res["methods"][name] = dict(wrong_ticks=int(s["wrong"][g].sum()),wrong_binary=int((s["early"][g]!=early).sum()),
                severe=int(s["severe"][g].sum()),misses=int(s["misses"][g].sum()),
                balanced_accuracy=bal,median_end_mm=float(np.median(s["endpoint_mm"][g])),
                median_abs_end_mm=float(np.median(s["abs_endpoint_mm"][g])),
                shape_mae=interval(s["shape_mae"]),shape_wrong=int(s["shape_wrong"][g].sum()))
        res["paired_excess_timing_error"]=interval(forecast["wrong"].astype(float)-observed["wrong"])
        res["paired_excess_binary_error"]=interval((forecast["early"]!=(truecross<=2)).astype(float)-(observed["early"]!=(truecross<=2)))
        res["excess_shape_mae_over_linear"]={k:interval(sets[k]["shape_mae"]-constant["shape_mae"]) for k in ("observed","forecast","forecast_refit")}
        result["groups"][label]=res
    (HERE/"cube-block-timing-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    with (HERE/"cube-block-timing-cases.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow(["episode","block_start_archive_row","net_mm","true_half_tick","observed_half_tick","forecast_half_tick","forecast_refit_half_tick","forecast_relative_end_mm","forecast_absolute_end_mm","accurate_displacement","shape_mae_observed","shape_mae_forecast","shape_mae_linear"])
        for i,e in enumerate(ids[mask]):
            out.writerow([e,d["clips"][mask][i]+15,1000*length[i],truecross[i],observed["cross"][i],forecast["cross"][i],refit["cross"][i],forecast["endpoint_mm"][i],forecast["abs_endpoint_mm"][i],forecast["good"][i],observed["shape_mae"][i],forecast["shape_mae"][i],constant["shape_mae"][i]])
    print(json.dumps(result["groups"]["all"],indent=2))


if __name__ == "__main__":
    run()
