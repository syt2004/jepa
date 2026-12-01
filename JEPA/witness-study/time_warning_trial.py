"""Seal two arrival-time predictions and test original CEM on cyclically shifted real action blocks."""
import sys

import numpy as np
import torch

from action_bounds import dump, hash_file, optimize
from alias_start import OUT, load
from first_hit import reset
from gradient_conflict import first
from physical_risk import trajectory
from physics import environment
from prospective import model_for
from task_units import FIELD, error_units, native
from time_warning import TASKS


def group(task, episodes):
    return episodes // 101 if task == "pusht" else episodes


def within_goal(task, states, goals):
    distance = error_units(task, states, goals)
    return distance <= 1 if task == "cube" else distance < 1


def features(path, start, goal):
    start_cost = np.log1p(((start - goal) ** 2).sum(-1))
    costs = np.log1p(((path - goal[:, None]) ** 2).sum(-1))
    times = np.broadcast_to(np.arange(1, 6) / 5, costs.shape)
    initial = np.broadcast_to(start_cost[:, None], costs.shape)
    return np.stack([initial, times, costs, np.minimum.accumulate(costs, axis=1)], axis=-1)


@torch.inference_mode()
def path_for(model, p, a, h):
    u = torch.from_numpy(((a - p["mean"]) / p["sd"]).astype("float32")).reshape(len(a), 5, -1)
    return trajectory(model, torch.from_numpy(h.copy()).reshape(len(h), 1, -1), u).numpy()


def fit_heads(task, model, test):
    xs, ys, included = [], [], []
    reserved = set(group(task, test["eps"]))
    seen = set()
    for cohort in ("timing", "replication"):
        with np.load(OUT.parent / cohort / task / "observations.npz") as p:
            ids = np.array([i for i, ep in enumerate(p["eps"]) if group(task, ep) not in reserved and ep not in seen])
            if not len(ids):
                continue
            seen.update(p["eps"][ids])
            included.extend(p["eps"][ids].tolist())
            n = len(p["eps"])
            states = native(task, p[FIELD[task]][2*n:8*n]).reshape(n, 6, -1)[ids]
            z = p["anchors"][ids]
            np.testing.assert_array_equal(z[:, 0], p["start"][ids])
            pred = path_for(model, p, p["actions"][ids], z[:, 0])
            for j in range(1, 6):
                hit = within_goal(task, states[:, 1:], states[:, j:j+1])
                ys.append(np.maximum.accumulate(hit, axis=1).reshape(-1).astype(float))
                xs.append(features(pred, z[:, 0], z[:, j]).reshape(-1, 4))
    x, y = np.concatenate(xs), np.concatenate(ys)
    heads = []
    for used in (2, 4):
        design = x[:, :used]
        mean, sd = design.mean(0), design.std(0).clip(1e-8)
        centered = (design - mean) / sd
        beta = np.linalg.solve(centered.T @ centered / len(y) + .01 * np.eye(used),
                               centered.T @ (y - y.mean()) / len(y))
        heads.append((mean, sd, beta, y.mean()))
    return heads, included


def predicted_steps(x, head):
    mean, sd, beta, bias = head
    prob = (((x[..., :len(mean)] - mean) / sd) @ beta + bias).clip(0, 1)
    cdf = np.maximum.accumulate(prob, axis=1)
    return 5 * (1 + (1 - cdf[:, :4]).sum(axis=1))


def prepare(task):
    torch.set_num_threads(1)
    source = OUT / ("repeat-" + task)
    dest = OUT / ("time-" + task)
    dest.mkdir(exist_ok=True)
    assert not (dest / "seal.json").exists()
    assert hash_file(source / "input.npz") == load(source / "seal.json")["input.npz"]
    with np.load(source / "input.npz") as z:
        p = dict(z)
    old = load(source / "forecast.json")
    a = np.stack([p["actions"], np.roll(p["actions"], -5, axis=1)], axis=1)
    np.testing.assert_array_equal(np.roll(a[:, 1], 5, axis=1), a[:, 0])
    h = np.repeat(p["start"], 2, axis=0)
    goal = np.repeat(p["goal"], 2, axis=0)
    model = model_for(task, len(p["sd"]))
    heads, included = fit_heads(task, model, p)
    pred = path_for(model, p, a.reshape(-1, 25, a.shape[-1]), h)
    x = features(pred, h, goal)
    image, learned = [predicted_steps(x, head).reshape(-1, 2) for head in heads]
    env, push = environment(task)
    rows = []
    for q, pair in enumerate(a):
        steps = [first(task, env, push, p, q, plan) for plan in pair]
        initial, target = reset(task, env, push, p, q, True)
        inside = bool(env.eval_state(target, initial)[0]) if task == "pusht" else bool(within_goal(task, initial, target))
        assert (old[q]["episode"], old[q]["k"]) == (p["eps"][q], steps[0])
        rows.append(dict(q=q, episode=int(p["eps"][q]), group=int(group(task, p["eps"][q])),
                         initial=inside, before=steps, image=image[q].tolist(), learned=learned[q].tolist(),
                         cost=x[2*q:2*q+2, -1, 2].tolist()))
    dump(dest / "forecast.json", dict(train_episodes=included, rows=rows))
    np.save(dest / "actions.npy", a)
    dump(dest / "seal.json", {f: hash_file(dest / f) for f in ("actions.npy", "forecast.json")})
    print(task, len(included), len(rows), sum(all(r["before"]) for r in rows), flush=True)


def search(task, shard):
    torch.set_num_threads(1)
    for t in TASKS:
        assert (OUT / ("time-" + t) / "seal.json").exists()
    source = OUT / ("repeat-" + task)
    with np.load(source / "input.npz") as z:
        p = dict(z)
    dest = OUT / ("time-" + task)
    assert all(hash_file(dest / k) == digest for k, digest in load(dest / "seal.json").items())
    pairs = np.load(dest / "actions.npy")
    rows = load(dest / "forecast.json")["rows"]
    model = model_for(task, len(p["sd"]))
    env, push = environment(task)
    for r in rows[shard::2]:
        q = r["q"]
        target = dest / f"outcome-{q}.json"
        if target.exists():
            assert load(target)["episode"] == r["episode"]
            continue
        plan = optimize(model, p, p["start"][q], p["goal"][q], pairs[q], 510241 + q, False)
        full = [first(task, env, push, p, q, u) for u in plan]
        half = [first(task, env, push, p, q, u) for u in (plan + pairs[q]) / 2]
        dump(target, dict(episode=r["episode"], full=full, half=half))
    print(task, shard, "completed", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        search(sys.argv[2], int(sys.argv[3]))
