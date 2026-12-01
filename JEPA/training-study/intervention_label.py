"""Use a held-out, history-predictable repair as a ruler for a real successor label."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from learnable_repair import HERE, ROOT, SEEDS, TASKS, panel, model_for, train_probe, ridge
from path_repair import predict_oof


@torch.no_grad()
def run(task, sgd=False):
    clips = [panel(task, ROOT / part / task / "observations.npz")
             for part in ("prospective", "timing", "replication")]
    z, u = (torch.cat([clip[i] for clip in clips]) for i in (0, 1))
    ids = np.concatenate([clip[2] for clip in clips])
    model = model_for(task, u.shape[-1] // 5).eval().requires_grad_(False)
    layer = model.pred_proj.net[-1]

    def features(path, actions):
        hidden = model.predictor(path[:, -3:], actions[:, -3:])
        return model.pred_proj.net[:-1](hidden[:, -1])

    def windows(v, length):
        return torch.stack([v[:, i:i+length] for i in range(3)], 1).flatten(0, 1)

    x = windows(z, 4)
    a = windows(model.action_encoder(u), 3)
    h = features(x[:, :2], a[:, :2])
    pred = layer(h)
    error = x[:, 2] - pred
    repair, _ = predict_oof(h, error, ids)
    def read(mid):
        return layer(features(torch.cat([x[:, :2], mid[:, None]], 1), a))
    start = read(pred)
    delta = read(pred + repair) - start
    future_error = x[:, 3] - start
    def dot(first, second):
        return (first * second).sum(1, keepdim=True)
    power = dot(repair, repair)
    span_power = dot(delta, delta)
    def coefficient(num, den):
        return (num / den.clamp_min(1e-16)).clamp(0, 1)
    one = coefficient(dot(repair, error), power)
    joint = coefficient(dot(repair, error) + dot(delta, future_error), power + span_power)
    # Exact minimizer on a bounded segment for the affine approximation to the reader.
    # The target keeps every component of the original observation orthogonal to repair.
    shift = (joint - one)
    shuffled = shift.reshape(len(ids), 3, 1).roll(1, 0).reshape_as(shift)
    labels = {"calibration": error, "joint": error + shift * repair,
              "wrong": error + shuffled * repair, "constant": error + shift.mean() * repair}
    hd = h.double()
    w, b, penalty = train_probe(hd, error.double(), ids.repeat(3))
    def fit_label(y):
        if penalty == "zero":
            return w, b
        if penalty == "bias":
            return w, y.double().mean(0)
        return ridge(hd, y.double(), penalty)
    edits = {k:fit_label(y) for k, y in labels.items()}
    if sgd:
        # Exact same batches and base loss as the archived ordinary two-step head training.
        full = model.predictor(x[:, :3], a)
        clean_h = model.pred_proj.net[:-1](full.flatten(0, 1)).reshape(len(x), 3, -1)
        controls = json.loads((HERE / f"path-repair-{task}.json").read_bytes())
        assert controls["train"] == ids.tolist()
        sgd_edits = {}
        for seed in SEEDS:
            for arm in ("one", *labels):
                with torch.enable_grad():
                    w = layer.weight.detach().clone().requires_grad_()
                    b = layer.bias.detach().clone().requires_grad_()
                    opt = torch.optim.AdamW([w, b], lr=5e-5, weight_decay=.001)
                    rng = torch.Generator().manual_seed(seed+315)
                    for _ in range(48):
                        idx = torch.randint(len(x), (16,), generator=rng)
                        output = F.linear(clean_h[idx], w, b)
                        loss = (output - x[idx, 1:]).square().mean()
                        if arm in labels:
                            loss = loss + (output[:, 1] - (pred+labels[arm])[idx]).square().mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([w,b], 1., error_if_nonfinite=True)
                        opt.step()
                sgd_edits[f"{arm}_{seed}"] = (w.detach()-layer.weight, b.detach()-layer.bias)
        edits = {k:(dw.T, db) for k,(dw,db) in sgd_edits.items()}
    actual = read(pred + joint * repair)
    affine = start + joint * delta
    pack = {"train":ids.tolist(), "penalty":penalty, "train_shift_abs":float(shift.abs().mean()),
            "train_shift_mean":float(shift.mean()),
            "train_affine_relative_rms":float(((actual-affine).square().sum() /
                                              (actual-start).square().sum().clamp_min(1e-12)).sqrt()), "eval":{}}
    for split, path in (("primary", HERE / f"separation-holdout-{task}.npz"),
                        ("repeat", HERE / f"fresh-{task}.npz")):
        tz, tu, tids = panel(task, path)
        assert not set(ids).intersection(tids)
        ta = model.action_encoder(tu)
        scores = {}
        for arm, (dw, db) in edits.items():
            path = tz[:, :1]
            for j in range(5):
                th = features(path, ta[:, :j+1])
                nz = F.linear(th, layer.weight + dw.T.float(), layer.bias + db.float())
                path = torch.cat([path, nz[:, None]], 1)
            scores[arm] = (path[:, 1:]-tz[:, 1:]).square().mean(-1).T.tolist()
        pack["eval"][split] = {"ids":tids.tolist(), "mse":scores}
        if sgd:
            assert controls["ids"][split] == tids.tolist()
            for row in controls["arms"]["one"]:
                np.testing.assert_allclose(scores[f"one_{row['seed']}"], row["mse"][split], rtol=6e-5, atol=1e-6)
    experiment = "intervention-sgd" if sgd else "intervention-label"
    (HERE / f"{experiment}-{task}.json").write_text(json.dumps(pack, allow_nan=False))
    print(task, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task, "--sgd" in sys.argv)
