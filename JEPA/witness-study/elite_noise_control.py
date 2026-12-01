"""Isolate prefix motion induced by CEM selection when the scorer cannot read prefix noise."""
import sys

import numpy as np
import torch

from alias_start import OUT, dump, load
from gradient_conflict import first
from loss import forecast
from path_margin_report import describe, weights
from physics import environment
from prospective import model_for
from suffix_search import study
from time_warning import TASKS


def elite_weights(cost):
    cut = cost.kthvalue(30).values
    better, tied = cost < cut, cost == cut
    return (better.float() + tied.float() * ((30 - better.sum()) / tied.sum())) / 30


@torch.inference_mode()
def run(task, batch):
    torch.set_num_threads(1)
    new = batch == "replication"
    folder = OUT / (("repeat-" if new else "suffix-") + task)
    rows = [r for r in load(folder / "forecast.json") if "index" in r]
    starts = np.load(folder / "starts.npy")
    env, push = environment(task)
    model = model_for(task, starts.shape[-1])
    if new:
        with np.load(folder / "input.npz") as z:
            pack = dict(z)
    else:
        cohorts = study(task)
        archive = load(folder / "elite-prefix.json")
    records = []
    for r in rows:
        i, q, k = r["index"], r["q"], r["k"]
        if new:
            original = pack["actions"][q]
        else:
            _, pack, cases, actions = cohorts[r["batch"]]
            original = actions[next(j for j, case in enumerate(cases) if case["episode"] == r["episode"]), 0]
        dim = starts.shape[-1]
        base = torch.tensor((starts[i] - pack["mean"]) / pack["sd"], dtype=torch.float32)
        seed = (691207 if new else 450977) + i
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn((300, 5, 5*dim), generator=gen).reshape(300, 25, dim)
        noise[0] = 0
        # Same 150 suffix samples for both designs. The second prefix is independent or mirrored.
        shared = noise.clone()
        shared[1::2, k:] = shared[::2, k:].clone()
        shared[1] = 0
        mirror = shared.clone()
        mirror[1::2, :k] = -mirror[::2, :k]
        h = torch.from_numpy(pack["start"][q]).reshape(1, 1, -1).expand(300, 1, -1)
        goal = torch.from_numpy(pack["goal"][q]).reshape(1, -1)
        result = {}
        for name, e, blind in (("ordinary", noise, False), ("blind", noise, True),
                               ("shared", shared, False), ("mirror", mirror, False),
                               ("blind_shared", shared, True), ("blind_mirror", mirror, True)):
            mus, weights_by_arm, outcomes = [], [], []
            for arm in (0, 1):
                sampled = base[arm] + e
                scoring = sampled.clone()
                if blind:
                    scoring[:, :k] = base[arm, :k]
                cost = (forecast(model, h, scoring.reshape(300, 5, -1)) - goal).square().sum(-1)
                if blind and name.startswith("blind_"):
                    np.testing.assert_allclose(cost[::2].numpy(), cost[1::2].numpy(), atol=1e-5, rtol=2e-6)
                    cost = cost[::2].repeat_interleave(2)
                coeff = elite_weights(cost)
                if name == "ordinary":
                    mu = sampled[cost.topk(30, largest=False).indices].mean(0)
                else:
                    mu = torch.einsum("n,ntd->td", coeff, sampled)
                with_tail = original.copy().astype(float)
                with_tail[:k] = mu[:k].numpy() * pack["sd"] + pack["mean"]
                outcomes.append(first(task, env, push, pack, q, with_tail))
                mus.append(mu[:k].numpy().astype(float))
                weights_by_arm.append(coeff.numpy())
            shift = float(np.mean((mus[0] - mus[1])**2))
            delta_w = weights_by_arm[0] - weights_by_arm[1]
            null_ms = float((delta_w**2).sum() * e[:, :k].var(0, unbiased=True).mean()) if name in ("ordinary","blind") else None
            result[name] = dict(ms=shift, null_ms=null_ms, first=outcomes)
        if not new:
            assert np.isclose(result["ordinary"]["ms"], archive[i]["prefix_rms"]**2, rtol=1e-4, atol=1e-9)
            assert result["ordinary"]["first"] == archive[i]["same_tail"]
        assert result["blind_mirror"]["ms"] < 1e-9 and result["blind_mirror"]["first"] == [k, k]
        records.append(dict(task=task, episode=r["episode"], group=r["group"], k=k, results=result))
    dump(folder / "sampling-control.json", records)
    print(task, batch, len(records), flush=True)


def report(batch):
    folders = [OUT / (("repeat-" if batch == "replication" else "suffix-") + t) for t in TASKS]
    rows = [r for folder in folders for r in load(folder / "sampling-control.json")]
    w = weights(rows)
    w /= w.sum(1, keepdims=True)
    results = {}
    for name in rows[0]["results"]:
        entry = [r["results"][name] for r in rows]
        ms = np.array([e["ms"] for e in entry])
        hit = np.array([e["first"] for e in entry]) > 0
        results[name] = dict(n=len(rows), rms=float(np.sqrt(ms.mean())),
                             discordant=int((hit[:, 0] != hit[:, 1]).sum()),
                             success=describe(w @ hit.mean(1)), hits=int(hit.sum()))
        if entry[0]["null_ms"] is not None:
            null = np.array([e["null_ms"] for e in entry])
            results[name]["null_rms"] = float(np.sqrt(null.mean()))
            results[name]["ms_over_null"] = describe((w @ ms) / (w @ null))
    def outcomes(name):
        return (np.array([r["results"][name]["first"] for r in rows]) > 0).mean(1)
    results["mirror_over_matched"] = describe(w @ (outcomes("mirror") - outcomes("shared")))
    results["mirror_over_ordinary"] = describe(w @ (outcomes("mirror") - outcomes("ordinary")))
    dump(OUT / f"sampling-control-{batch}.json", results)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2])
