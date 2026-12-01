"""Test pre-search choices between commands implementing the same successful trajectory."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from action_bounds import OUT as PREVIOUS, dump, hash_file, optimize
from first_hit import reset
from gradient_conflict import first
from loss import forecast
from physics import environment
from prospective import model_for

OUT = Path(__file__).resolve().parent / "alias-start"
SEEDS = (294163, 856721)


def load(path):
    return json.loads(path.read_bytes())


def initial_state_path(task, env, push, pack, q, action):
    reset(task, env, push, pack, q, False)
    states = []
    for u in action:
        _, _, _, truncated, _ = env.step(u)
        assert not truncated
        if task == "reacher":
            state = np.concatenate((env.info["qpos"], env.info["qvel"]))
        else:
            state = env.agent_position.numpy()
        states.append(state.copy())
    return np.asarray(states)


@torch.inference_mode()
def latent_scores(model, pack, q, base, indices):
    variants = np.repeat(base[None], len(indices) + 1, axis=0)
    sd = pack["sd"]
    for j, ix in enumerate(indices, 1):
        t, d = np.unravel_index(ix, base.shape)
        variants[j, t, d] -= np.sign(base[t, d]) * sd[d]
    action = torch.tensor((variants-pack["mean"])/sd, dtype=torch.float32).reshape(len(variants), 5, -1)
    h = torch.from_numpy(pack["start"][q]).reshape(1, 1, -1).expand(len(variants), 1, -1)
    z = forecast(model, h, action)
    return (z[1:]-z[:1]).square().sum(-1).numpy()


def prepare(task):
    torch.set_num_threads(1)
    dest = OUT / task
    dest.mkdir(exist_ok=True)
    assert not (dest / "seal.json").exists()
    with np.load(PREVIOUS / task / "fresh.npz") as z:
        pack = dict(z)
    model = model_for(task, len(pack["sd"]))
    env, push = environment(task)
    rows, starts = [], []
    for q, natural in enumerate(pack["actions"]):
        row = dict(q=q, episode=int(pack["eps"][q]))
        rows.append(row)
        if not first(task, env, push, pack, q, natural):
            continue
        rng = np.random.default_rng(383917+q)
        # Random tie-breaking prevents exact boundary values concentrating in early blocks.
        order = np.lexsort((rng.random(natural.size), -np.abs(natural).ravel()))
        for n in (8, 6, 4, 2):
            indices = np.sort(order[:n])
            base = np.array(natural, dtype=float)
            base.flat[indices] = np.sign(base.flat[indices])
            hit = first(task, env, push, pack, q, base)
            if hit:
                break
        else:
            continue
        split = np.array([i for coin in rng.integers(2, size=n//2) for i in (coin, 1-coin)])
        pair = np.repeat(base[None], 2, axis=0)
        sd = np.broadcast_to(pack["sd"], base.shape).ravel()
        for side in (0, 1):
            chosen = indices[split == side]
            pair[side].flat[chosen] += 2*sd[chosen]*np.sign(base.flat[chosen])
        np.testing.assert_equal(np.clip(pair, -1, 1), np.stack([base, base]))
        path = initial_state_path(task, env, push, pack, q, base)
        for a in pair:
            np.testing.assert_equal(path, initial_state_path(task, env, push, pack, q, a))
            assert first(task, env, push, pack, q, a) == hit
        leverage = latent_scores(model, pack, q, base, indices)
        scores = [float(leverage[split == side].sum()) for side in (0, 1)]
        noise = rng.normal(size=(32, *base.shape))
        noise = np.concatenate([noise, -noise]) * pack["sd"]
        physical, release = [], []
        for side, a in enumerate(pair):
            physical.append(sum(bool(first(task, env, push, pack, q, a+e)) for e in noise))
            inward = (a+noise).reshape(64,-1)[:,indices]*np.sign(base.flat[indices]) < 1
            release.append([float(inward[:,split==k].mean()) for k in (side,1-side)])
        row.update(index=len(starts), hit=hit, selected=indices.tolist(), side=split.tolist(),
                   leverage=leverage.tolist(), scores=scores, probe=physical, release=release)
        starts.append(pair)
    np.save(dest / "starts.npy", np.array(starts))
    dump(dest / "forecast.json", rows)
    dump(dest / "seal.json", {p:hash_file(dest/p) for p in ("starts.npy", "forecast.json")})
    print(task, len(starts), "sealed", flush=True)


def run(task, seed):
    assert seed in SEEDS
    torch.set_num_threads(1)
    dest = OUT / task
    assert all(hash_file(dest/p)==v for p,v in load(dest/"seal.json").items())
    with np.load(PREVIOUS / task / "fresh.npz") as z:
        pack = dict(z)
    starts = np.load(dest / "starts.npy")
    model = model_for(task, len(pack["sd"]))
    env, push = environment(task)
    for row in load(dest / "forecast.json"):
        if "index" not in row:
            continue
        q = row["q"]
        output = dest / f"search-{seed}-{q}.json"
        if output.exists():
            assert load(output)["episode"] == row["episode"]
            continue
        pair = starts[row["index"]]
        result = optimize(model, pack, pack["start"][q], pack["goal"][q], pair, seed+q, False)
        hits = [first(task, env, push, pack, q, a) for a in result]
        with torch.inference_mode():
            raw = np.concatenate([pair, result])
            u = torch.tensor((raw-pack["mean"])/pack["sd"], dtype=torch.float32).reshape(4,5,-1)
            h = torch.from_numpy(pack["start"][q]).reshape(1,1,-1).expand(4,1,-1)
            costs = (forecast(model,h,u)-torch.from_numpy(pack["goal"][q]).reshape(1,-1)).square().sum(-1)
        dump(output, dict(q=q, episode=row["episode"], first=hits, costs=costs.tolist(), actions=result.tolist()))
        print(task, seed, row["index"]+1, len(starts), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        run(sys.argv[2], int(sys.argv[3]))
