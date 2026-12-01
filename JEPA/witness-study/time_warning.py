"""Compare pre-search first-hit time with the predictive content of an independent search seed."""
import hashlib
import json
from pathlib import Path

import numpy as np

from path_margin_report import auc, describe, weights


ROOT = Path(__file__).resolve().parent
DEST = ROOT / "alias-start"
TASKS = ("tworooms", "reacher", "pusht", "cube")


def read(path):
    return json.loads(path.read_bytes())


def summarize_pairs(rows):
    w = weights(rows)
    w /= w.sum(axis=1, keepdims=True)
    times = np.array([r["after"] for r in rows])
    assert times.shape == (len(rows), 2, 2) and np.all((times >= 0) & (times <= 25))
    hit = (times > 0).astype(int)
    difference = hit[:, :, 0] - hit[:, :, 1]
    duration = np.where(hit, times, 26)
    faster = np.sign(duration[:, :, 1] - duration[:, :, 0])
    before = np.array([r["before"] for r in rows])
    assert np.all((before >= 1) & (before <= 25))
    prefer_early = np.sign(before[:, 1] - before[:, 0])
    seed_product = difference.prod(axis=1)
    secondary = (faster[:, ::-1] * difference).mean(axis=1) / 2
    same_success = hit[:, :, 0] * hit[:, :, 1]
    supported_by_timing = ((same_success * faster)[:, ::-1] * difference)
    np.testing.assert_allclose(secondary, seed_product / 2 + supported_by_timing.mean(axis=1) / 2)
    metrics = {
        "pre_search_earlier_gain": prefer_early * difference.mean(axis=1) / 2,
        "other_seed_binary_gain": seed_product / 2,
        "other_seed_time_gain": secondary,
        "extra_from_ordering_two_successes": supported_by_timing.mean(axis=1) / 2,
        "posthoc_winner_gain": np.abs(difference).mean(axis=1) / 2,
        "second_moment_estimate": seed_product,
    }
    return dict(n=len(rows), same_before=int((prefer_early == 0).sum()),
                discordant=int(np.abs(difference).sum()),
                repeated=int((seed_product > 0).sum()), reversed=int((seed_product < 0).sum()),
                informative_timing=int(np.abs(supported_by_timing).sum()),
                scores={name: describe(w @ x) for name, x in metrics.items()})


def summarize_natural(rows):
    w = weights(rows)
    before = np.array([r["steps"][0] for r in rows])
    assert np.all(before > 0)
    fail = np.array([r["steps"][1] == 0 for r in rows])
    value = np.array([int(r["steps"][2] > 0) - int(r["steps"][1] > 0) for r in rows])
    scores = {"first_hit": before, "image": np.array([r["image"] for r in rows])}
    estimates = {}
    for name, score in scores.items():
        gain = np.zeros(len(w))
        risk = np.zeros(len(w))
        aucs = []
        by_task = {}
        for task in TASKS:
            ids = np.array([i for i, r in enumerate(rows) if r["task"] == task])
            area = auc(fail[ids], score[ids], w[:, ids])
            aucs.append(area)
            by_task[task] = float(area[0]) if np.isfinite(area[0]) else None
            remaining = w[:, ids].sum(axis=1) / 2
            for level in sorted(set(score[ids]), reverse=True):
                group = ids[score[ids] == level]
                mass = w[:, group].sum(axis=1)
                take = np.minimum(remaining, mass)
                fraction = np.divide(take, mass, out=np.zeros_like(take), where=mass > 0)
                gain += (fraction - .5) * (w[:, group] @ value[group])
                risk += (2 * fraction - 1) * (w[:, group] @ fail[group])
                remaining -= take
            np.testing.assert_allclose(remaining, 0)
        estimates[name] = dict(
            auc=describe(np.mean(aucs, axis=0)), per_environment_auc=by_task,
            upper_minus_lower_failure=describe(2 * risk / w.sum(axis=1)),
            allocation_gain=describe(gain / w.sum(axis=1)))
    return dict(n=len(rows), failures=int(fail.sum()), scores=estimates)


def analyze():
    pairs = {name: [] for name in ("equal-source", "mean-edit", "same-prefix", "same-trajectory")}
    natural = {name: [] for name in ("factual-support", "prospective", "task-units")}
    for task in TASKS:
        first_hit_dir = ROOT / "first-hit" / task
        group = lambda ep: ep // 101 if task == "pusht" else ep
        for name in ("equal-source", "mean-edit"):
            for r in read(first_hit_dir / f"paths-{name}.json"):
                pairs[name].append(dict(task=task, group=group(r["episode"]),
                    before=[a["first"] for a in r["before"]],
                    after=[[a["first"] for a in seed] for seed in r["after"]]))
        modes = [("same-prefix", f"repeat-{task}", (691207, 347843), "k", "index")]
        if task in ("reacher", "tworooms"):
            modes.append(("same-trajectory", task, (294163, 856721), "hit", "q"))
        for name, dirname, seeds, step, key in modes:
            folder = DEST / dirname
            for file, digest in read(folder / "seal.json").items():
                assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == digest
            for r in read(folder / "forecast.json"):
                if "index" in r:
                    runs = [read(folder / f"search-{seed}-{r[key]}.json") for seed in seeds]
                    assert all(s["episode"] == r["episode"] for s in runs)
                    pairs[name].append(dict(task=task, group=group(r["episode"]), before=[r[step]] * 2,
                                            after=[s["first"] for s in runs]))
        half = {r["episode"]: r for r in read(ROOT / "path-margin" / f"{task}-half.json")
                if r["batch"] == "factual-support"}
        image = read(ROOT / "factual-support" / task / "scores.json")
        for r in read(first_hit_dir / "paths-natural.json"):
            q, ep = r["q"], r["episode"]
            assert ep == image[q]["episode"] and q == half[ep]["q"]
            natural["factual-support"].append(dict(task=task, group=group(ep),
                image=image[q]["decoded_motion"], steps=[r["before"]["first"], r["after"]["first"], half[ep]["half"][0][0]]))
        for r in read(ROOT / "path-margin" / f"transfer-{task}-paths.json"):
            if r["steps"][0]:
                natural[r["batch"]].append(dict(task=task, group=r["group"], image=r["score"], steps=r["steps"]))
    return dict(pairs={k: summarize_pairs(v) for k, v in pairs.items()},
                natural={k: summarize_natural(v) for k, v in natural.items()})


if __name__ == "__main__":
    (DEST / "time-warning.json").write_text(json.dumps(analyze(), indent=2, allow_nan=False))
