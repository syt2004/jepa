"""Test equal-first-order-loss, equal-length reflections of an actual LeWM output-layer update."""
import json
import time
import sys
import numpy as np
import torch
from method_pilot import HERE, ROOT, TASKS, SEEDS, panel, model_for


def unit(v):
    return v / torch.linalg.vector_norm(v).clamp_min(1e-14)

def equal_loss_update(delta, g, q, h):
    """Minimize the next-frame linearized loss on an exact one-step-MSE ellipse."""
    # Both basis vectors are tangent to the one-step loss. Reorthogonalize in FP64.
    delta, g, q = delta.double(), unit(g.double()), q.double()
    t1 = delta - torch.dot(delta, g)*g
    b1 = unit(t1)
    t2 = q - torch.dot(q, g)*g
    b2 = unit(t2 - torch.dot(t2, b1)*b1)
    if b1.norm() < .99 or b2.norm() < .99:
        return delta.float()
    basis = torch.stack([b1, b2])
    h = h.reshape(-1, h.shape[-1]).double()
    h = torch.cat([h, torch.ones(len(h), 1, dtype=h.dtype)], dim=1)
    def outputs(v):
        return (v.reshape(-1, h.shape[1]) @ h.T).flatten()
    base = outputs(delta)
    images = torch.stack([outputs(b) for b in basis])
    gram = images @ images.T
    if torch.linalg.eigvalsh(gram)[0] <= torch.trace(gram)*1e-12:
        return delta.float()
    a = images @ base
    b = basis @ q
    inverse_a, inverse_b = torch.linalg.solve(gram, torch.stack([a,b], dim=1)).T
    value = torch.dot(b, inverse_b)
    if value <= 1e-24:
        return delta.float()
    radius_ratio = (torch.dot(a, inverse_a).clamp_min(0)/value).sqrt()
    return (delta + (-inverse_a-radius_ratio*inverse_b) @ basis).float()


def run(task, equal=False, budget=False, batch_solver=False):
    if batch_solver:
        from batch_ellipse import batch_update
    panels = [panel(task, ROOT / split / task / "observations.npz") for split in ("prospective", "timing", "replication")]
    z = torch.cat([p[0] for p in panels])
    raw = torch.cat([p[1] for p in panels])
    ids = np.concatenate([p[2] for p in panels])
    tz, tu, tids = panel(task, HERE / f"fresh-{task}.npz")
    assert len(np.unique(np.r_[ids, tids])) == len(ids)+len(tids)
    # Reinitialize from deployment weights; reserve 32 training-panel episodes before any update.
    perm = np.random.default_rng(5538063).permutation(len(ids))
    hold, train = perm[:32], perm[32:]
    tz, tu = torch.cat([tz, z[hold]]), torch.cat([tu, raw[hold]])
    z, raw = z[train], raw[train]
    model = model_for(task, raw.shape[-1]//5).requires_grad_(False)
    action, test_action = model.action_encoder(raw), model.action_encoder(tu)
    layer = model.pred_proj.net[-1]
    init = {k: v.clone() for k, v in layer.state_dict().items()}
    with torch.no_grad():
        features = []
        for off in range(0 if budget else 3):
            h = model.predictor(z[:, off:off+3], action[:, off:off+3])
            features.append(model.pred_proj.net[:-1](h.flatten(0, 1)).reshape(len(z), 3, -1))
        if features:
            features = torch.stack(features, dim=1)

    @torch.no_grad()
    def predict_path(start, actions):
        path = start[:, None]
        for j in range(5):
            pred = model.predict(path[:, -3:], actions[:, max(0,j-2):j+1])[:, -1:]
            path = torch.cat([path, pred], dim=1)
        return path[:, 1:]

    @torch.no_grad()
    def evaluate():
        path = predict_path(tz[:, 0], test_action)
        return (path-tz[:, 1:]).square().mean(-1).T.tolist()

    if budget:
        old = np.load(ROOT / task / "observations.npz")
        factor = 101 if task == "pusht" else 1
        seen = set(np.r_[ids, tids, old["eps"] // factor])
        old.close()
        starts, goals, controls, external_ids = [], [], [], []
        for path in (ROOT/"factual-support"/task/"observations.npz", ROOT/"support-holdout"/task/"test.npz"):
            with np.load(path) as ext:
                for i, ident in enumerate(ext["eps"] // factor):
                    if ident in seen:
                        continue
                    seen.add(ident)
                    external_ids.append(int(ident))
                    starts.append(ext["start"][i])
                    goals.append(ext["goal"][i])
                    controls.append((ext["actions"][i]-ext["mean"])/ext["sd"])
        estart, egoal = [torch.from_numpy(np.stack(xs)).float() for xs in (starts, goals)]
        external_a = model.action_encoder(torch.from_numpy(np.stack(controls).reshape(len(starts),5,-1)).float())
        def external_test():
            return (predict_path(estart, external_a)[:, -1]-egoal).square().mean(-1).tolist()

    pack = {"ids": np.r_[tids, ids[hold]].tolist(), "train": ids[train].tolist(), "prior_panel": len(tids),
            "steps": 72, "original": evaluate(), "results": {}}
    if budget:
        pack.update(budget_seconds=2., steps=None, external_ids=external_ids, external_native=external_test())
    layer.requires_grad_(True)
    for seed in SEEDS:
        arms = ["equal", "shuffled"] if equal else ["mse", "two_step", "reflect", "sham"]
        if budget:
            arms = ["equal","shuffled","mse","two_step"]
        for arm in np.random.default_rng(seed).permutation(arms):
            layer.load_state_dict(init)
            opt = torch.optim.AdamW(layer.parameters(), lr=5e-5, weight_decay=.001)
            batches = torch.Generator().manual_seed(seed+315)
            shams = torch.Generator().manual_seed(seed+657)
            active, moved, length_errors, first_errors, next_deltas = [], [], [], [], []
            mse_gap, output_gap = [], []
            tick = time.perf_counter()
            steps = 0
            while (time.perf_counter()-tick < pack["budget_seconds"] if budget else steps < pack["steps"]):
                steps += 1
                batch = torch.randint(len(z), (16,), generator=batches)
                off = torch.randint(3, (16,), generator=batches)
                t = off[:, None]+torch.arange(4)
                x, a = z[batch[:, None], t], action[batch[:, None], t[:, :3]]
                if budget:
                    hidden = model.predictor(x[:, :3], a)
                    h = model.pred_proj.net[:-1](hidden.flatten(0, 1)).reshape(len(x), 3, -1)
                else:
                    h = features[batch, off]
                pred = layer(h)
                loss = (pred-x[:, 1:]).square().mean()
                if arm == "two_step":
                    out = model.predict(torch.cat([x[:, :2], pred[:, 1:2]], dim=1), a)[:, -1]
                    loss = loss + (out-x[:, 3]).square().mean()
                if arm not in ("mse", "two_step"):
                    mid = pred[:, 1].detach().requires_grad_()
                    out = model.predict(torch.cat([x[:, :2], mid[:, None]], dim=1), a)[:, -1]
                    qmid = torch.autograd.grad((out-x[:, 3]).square().mean(), mid)[0].detach()
                    if arm == "shuffled":
                        qmid = qmid.roll(1, dims=0)
                    if not batch_solver:
                        q = torch.cat([qmid.T @ h[:, 1], qmid.sum(0)[:, None]], dim=1).flatten()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                if arm not in ("mse", "two_step"):
                    before = torch.cat([layer.weight.detach(), layer.bias.detach()[:, None]], dim=1)
                    if not batch_solver:
                        g = unit(torch.cat([layer.weight.grad, layer.bias.grad[:, None]], dim=1).flatten())
                opt.step()
                if arm not in ("mse", "two_step"):
                    with torch.no_grad():
                        if batch_solver:
                            delta = torch.cat([layer.weight,layer.bias[:,None]],dim=1)-before
                            candidate = before + batch_update(delta,h,pred.detach()-x[:,1:],qmid)
                            layer.weight.copy_(candidate[:,:-1])
                            layer.bias.copy_(candidate[:,-1])
                            continue
                        delta = (torch.cat([layer.weight, layer.bias[:, None]], dim=1)-before).flatten()
                        n = unit(q - g * torch.dot(g, q))
                        coeff = torch.dot(n, delta)
                        active.append(int(coeff > 0))
                        if arm == "sham" and coeff > 0:
                            r = unit(delta - torch.dot(delta, g)*g)
                            c = torch.dot(n, r).clamp(-1, 1)
                            noise = torch.randn(delta.shape, generator=shams)
                            noise = unit(noise - torch.dot(noise, g)*g - torch.dot(noise, r)*r)
                            n = c*r + torch.sqrt((1-c*c).clamp_min(0))*noise
                        new = delta - 2*coeff.clamp_min(0)*n
                        if equal:
                            new = equal_loss_update(delta, g, q, h)
                            def measure(step):
                                u = step.reshape_as(before)
                                move = torch.nn.functional.linear(h, u[:, :-1], u[:, -1])
                                return (pred.detach()+move-x[:, 1:]).square().mean(), move.square().sum()
                            ref_loss, ref_motion = measure(delta)
                            new_loss, new_motion = measure(new)
                            mse_gap.append(float((new_loss/ref_loss-1).abs()))
                            output_gap.append(float((new_motion/ref_motion-1).abs()))
                        mag = delta.norm().clamp_min(1e-14)
                        moved.append(float((new-delta).norm()/mag))
                        length_errors.append(float((new.norm()/mag-1).abs()))
                        first_errors.append(float(torch.dot(g, new-delta).abs()/mag))
                        next_deltas.append(float(torch.dot(unit(q), new-delta)/mag))
                        next_params = before + new.reshape_as(before)
                        layer.weight.copy_(next_params[:, :-1])
                        layer.bias.copy_(next_params[:, -1])
            seconds = time.perf_counter()-tick
            stats = {} if not active else {"activation": np.mean(active), "movement": np.mean(moved),
                    "length_error": max(length_errors), "first_error": max(first_errors),
                    "next_derivative_change": np.mean(next_deltas)}
            if mse_gap:
                stats.update(max_mse_gap=max(mse_gap), max_output_gap=max(output_gap))
            pack["results"].setdefault(arm, []).append({"seed":seed, "seconds":seconds, "stats":stats, "mse":evaluate()})
            if budget:
                pack["results"][arm][-1].update(steps=steps, external=external_test())
        print("reflection", task, seed, flush=True)
    name = "batch-budget" if batch_solver else "equal-budget" if budget else "equal" if equal else "reflection"
    (HERE / f"{name}-{task}.json").write_text(json.dumps(pack, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        batch_solver = "--batch-ellipse" in sys.argv
        run(task, "--equal-loss" in sys.argv or "--budget" in sys.argv or batch_solver,
            "--budget" in sys.argv or batch_solver, batch_solver)
