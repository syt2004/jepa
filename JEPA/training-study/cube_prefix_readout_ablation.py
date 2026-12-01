"""Hold every native endpoint fixed and measure the extra value of true interior labels."""
import json
import numpy as np
from cube_block_score import HERE, readout


def run():
    parts = {k: [] for k in ("z", "pred", "paths", "ids")}
    for b in range(0,288,48):
        with np.load(HERE/f"cube-block-timing-{b}-{b+48}.npz") as f:
            for k in parts:
                parts[k].append(f[k])
    d = {k:np.concatenate(v) for k,v in parts.items()}
    ids = d["ids"]
    train, test = ids<96, ids>=144
    z = d["z"].astype(float)
    real = z[:,5:]
    origin, final = real[:,0], d["pred"][:,-1].astype(float)
    frac = (np.arange(6)/5)[None,:,None]
    base = (1-frac)*origin[:,None]+frac*final[:,None]
    chord = (1-frac)*origin[:,None]+frac*real[:,-1:]
    directions = np.stack((origin-z[:,0],final-origin), axis=-1)
    responses = {"no_interior_labels":base, "interpolated_labels":chord, "true_labels":real}
    predictions = {}
    for name, truth in responses.items():
        curve = base.copy()
        for k in range(1,5):
            design = directions * (k/5)*(1-k/5)
            beta = np.linalg.lstsq(design[train].reshape(-1,2),
                (truth[train,k]-base[train,k]).ravel(),rcond=None)[0]
            curve[:,k] += design@beta
        np.testing.assert_array_equal(curve[:,-1],final)
        predictions[name] = curve[test]
    xyz = d["paths"][:,5:]
    decode,_ = readout(real,xyz,ids)
    target = xyz[test,1:5]-xyz[test,:1]
    origin_pos = decode(real[test,:1])
    scores = {}
    for name, p in predictions.items():
        loc = decode(p[:,1:5])-origin_pos
        scores[name] = dict(latent_mse=((p[:,1:5]-real[test,1:5])**2).mean((1,2)),
            position_mm=1000*np.linalg.norm(loc-target,axis=-1).mean(1),
            end_mse=((p[:,-1]-real[test,-1])**2).mean(1))
    draws = np.random.default_rng(24111).integers(test.sum(),size=(5000,test.sum()))
    summary = {name:{k:float(v.mean()) for k,v in s.items()} for name,s in scores.items()}
    differences = {}
    for control in ("no_interior_labels","interpolated_labels"):
        differences[control] = {}
        for metric in scores[control]:
            a = scores[control][metric]
            b = scores["true_labels"][metric]
            gains = (a-b)[draws].mean(1)
            differences[control][metric] = dict(reduction=float((a-b).mean()),
                ci95=np.quantile(gains,[.025,.975]).tolist(), relative_pct=float(100*(1-b.mean()/a.mean())))
    out = dict(n_train=int(train.sum()),n_test=int(test.sum()),methods=summary,benefit_of_real_labels=differences)
    (HERE/"cube-prefix-readout-ablation.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    run()
