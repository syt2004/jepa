"""Fixed-step replication on untouched endpoint episodes with locally norm-matched AdamW controls."""
import json
import numpy as np
import torch
from method_pilot import HERE, ROOT, TASKS, SEEDS, panel, model_for


def run(task):
    train = [panel(task, ROOT / name / task / "observations.npz")
             for name in ("prospective", "timing", "replication")]
    z = torch.cat([p[0] for p in train])
    controls = torch.cat([p[1] for p in train])
    probe_z, probe_controls, probe_ids = panel(task, HERE / f"fresh-{task}.npz")
    excluded = np.concatenate([p[2] for p in train] + [probe_ids])
    with np.load(ROOT / task / "observations.npz") as data:
        ids = data["eps"] // 101 if task == "pusht" else data["eps"]
        keep = ~np.isin(ids, excluded)
        ids = ids[keep]
        assert len(np.unique(ids)) == len(ids)
        start, goal = (torch.from_numpy(data[k][keep]).float() for k in ("start", "goal"))
        native_reference = np.mean((data["pred"][keep, 0] - data["goal"][keep])**2, axis=-1)
        raw = (data["actions"][keep] - data["mean"]) / data["sd"]
        test_actions = torch.from_numpy(raw.reshape(len(ids), 5, -1)).float()
    model = model_for(task, controls.shape[-1] // 5).requires_grad_(False)
    a = model.action_encoder(controls)
    ta = model.action_encoder(test_actions)
    probe_a = model.action_encoder(probe_controls)
    layer = model.pred_proj.net[-1]
    init = {k: v.clone() for k, v in layer.state_dict().items()}

    @torch.no_grad()
    def evaluate():
        path = start[:, None]
        for j in range(5):
            nxt = model.predict(path[:, -3:], ta[:, max(0, j-2):j+1])[:, -1:]
            path = torch.cat([path, nxt], dim=1)
        return (path[:, -1] - goal).square().mean(-1).tolist()

    # Cache penultimate activations only for teacher-forced windows, identical to eval-mode forward.
    with torch.no_grad():
        slots = []
        for offset in range(3):
            h = model.predictor(z[:, offset:offset+3], a[:, offset:offset+3])
            feat = model.pred_proj.net[:-1](h.flatten(0, 1)).reshape(len(z), 3, -1)
            torch.testing.assert_close(layer(feat), model.predict(z[:, offset:offset+3], a[:, offset:offset+3]),
                                       rtol=1e-4, atol=3e-5)
            slots.append(feat)
        slots = torch.stack(slots, dim=1)
    @torch.no_grad()
    def check_update(before, raw, directed, rotate):
        # Compare actual finite update candidates from the very same optimizer state.
        layer.weight.copy_(before[:, :-1])
        layer.bias.copy_(before[:, -1])
        hidden = model.predictor(probe_z[:, :2], probe_a[:, :2])[:, -1]
        feat = model.pred_proj.net[:-1](hidden)
        feat = torch.cat([feat, torch.ones(len(feat), 1)], dim=1)
        mid = feat @ before.T
        def read(x):
            return model.predict(torch.cat([probe_z[:, :2], x[:, None]], dim=1), probe_a[:, :3])[:, -1]
        base = read(mid)
        out = {}
        for key, delta in (("trust", directed), ("scalar", raw), ("rotated", rotate @ raw)):
            scaled = delta * (directed.norm() / delta.norm().clamp_min(1e-15))
            shift = feat @ scaled.T
            after = read(mid + shift)
            out[key] = {"write": shift.square().mean(-1).tolist(),
                        "read": (after-base).square().mean(-1).tolist()}
        return out

    pack = {"ids": ids.tolist(), "native": evaluate(), "steps": 72, "arms": {}, "update_checks": []}
    np.testing.assert_allclose(pack["native"], native_reference, rtol=3e-4, atol=3e-6)
    layer.requires_grad_(True)
    for seed in SEEDS:
        layer.load_state_dict(init)
        rng = torch.Generator().manual_seed(seed)
        ii = torch.randperm(len(z), generator=rng)[:32]
        real = z[ii, 2].detach().requires_grad_()
        future = model.predict(torch.cat([z[ii, :2], real[:, None]], dim=1), a[ii, :3])[:, -1]
        dirs = []
        for i in range(8):
            probe = torch.randn(future.shape, generator=rng)
            grad = torch.autograd.grad(future, real, probe, retain_graph=i < 7)[0]
            dirs.append(torch.nn.functional.normalize(grad.detach(), dim=-1))
        dirs = torch.cat(dirs)
        dim = dirs.shape[-1]
        s = torch.linalg.inv(torch.eye(dim) + dim * (dirs.T @ dirs) / len(dirs))
        q = torch.linalg.qr(torch.randn(dim, dim, generator=rng)).Q
        rotate = q @ s @ q.T
        for arm in ("mse", "two_step", "trust", "scalar", "rotated"):
            layer.load_state_dict(init)
            optim = torch.optim.AdamW(layer.parameters(), lr=5e-5, weight_decay=.001)
            sampler = torch.Generator().manual_seed(seed+315)
            for step in range(pack["steps"]):
                batch = torch.randint(len(z), (16,), generator=sampler)
                offset = torch.randint(3, (16,), generator=sampler)
                t = offset[:, None] + torch.arange(4)
                x = z[batch[:, None], t]
                pred = layer(slots[batch, offset])
                loss = (pred - x[:, 1:]).square().mean()
                if arm == "two_step":
                    ctx = torch.cat([x[:, :2], pred[:, 1:2]], dim=1)
                    out = model.predict(ctx, a[batch[:, None], t[:, :3]])[:, -1]
                    loss = loss + (out-x[:, 3]).square().mean()
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.)
                if arm in ("trust", "scalar", "rotated"):
                    before = torch.cat([layer.weight.detach(), layer.bias.detach()[:, None]], dim=1)
                optim.step()
                if arm in ("trust", "scalar", "rotated"):
                    with torch.no_grad():
                        raw = torch.cat([layer.weight, layer.bias[:, None]], dim=1) - before
                        directed = s @ raw
                        if arm == "trust" and step in (0, 11, 35, 71):
                            check = check_update(before, raw, directed, rotate)
                            pack["update_checks"].append({"seed": seed, "step": step+1, "values": check})
                        if arm != "trust":
                            alt = raw if arm == "scalar" else rotate @ raw
                            directed = alt * (directed.norm() / alt.norm().clamp_min(1e-15))
                        updated = before + directed
                        layer.weight.copy_(updated[:, :-1])
                        layer.bias.copy_(updated[:, -1])
            pack["arms"].setdefault(arm, []).append({"seed": seed, "mse": evaluate()})
        print("fixed-step replication", task, seed, flush=True)
    (HERE / f"matched-{task}.json").write_text(json.dumps(pack, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task)
