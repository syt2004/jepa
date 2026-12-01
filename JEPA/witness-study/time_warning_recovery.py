"""Separate failure to preserve the original arrival from subsequent recovery on the same rollout."""
import json
import sys

import numpy as np

from path_margin_report import describe, weights
from time_warning import DEST, ROOT, TASKS, read


def natural(rows):
    w = weights(rows)
    original = np.array([r["before"] for r in rows])
    actual = np.array([r["after"] for r in rows])
    missed = (actual == 0) | (actual > original)
    recovered = (actual > original)
    failed = actual == 0
    np.testing.assert_equal(missed.astype(int) - recovered, failed.astype(int))
    observations = dict(miss_original=missed, recover_by_25=recovered, fail_by_25=failed)
    if original.max() <= 20:
        observations["fail_by_k_plus_5"] = (actual == 0) | (actual > original + 5)
    allocation = np.zeros_like(w)
    for task in TASKS:
        ids = np.array([i for i, r in enumerate(rows) if r["task"] == task], dtype=int)
        if not len(ids):
            continue
        remaining = w[:, ids].sum(1) / 2
        for level in np.unique(original[ids])[::-1]:
            tied = ids[original[ids] == level]
            mass = w[:, tied].sum(1)
            taken = np.minimum(remaining, mass)
            fraction = np.divide(taken, mass, out=np.zeros_like(taken), where=mass > 0)
            allocation[:, tied] = w[:, tied] * fraction[:, None]
            remaining -= taken
        np.testing.assert_allclose(remaining, 0)
    total = w.sum(axis=1)
    def estimate(y):
        high = 2 * (allocation @ y) / total
        low = 2 * ((w - allocation) @ y) / total
        return dict(late=describe(high), early=describe(low), gap=describe(high - low))
    out = {name: estimate(data) for name, data in observations.items()}
    return dict(n=len(rows), counts={k: int(v.sum()) for k, v in observations.items()}, **out)


def pairs(rows):
    w = weights(rows)
    w /= w.sum(1, keepdims=True)
    pre = np.array([r["before"] for r in rows])
    times = np.array([r["after"] for r in rows])
    before_deadline = (times > 0) & (times <= pre[:, None])
    recovery = times > pre[:, None]
    np.testing.assert_equal((times > 0).astype(int), before_deadline.astype(int) + recovery)
    choice = np.sign(pre[:, 1] - pre[:, 0])
    gains = {}
    for name, outcome in (("preserved_original", before_deadline), ("recovered", recovery), ("any_success", times > 0)):
        diff = outcome[:, :, 0].astype(float) - outcome[:, :, 1]
        gains[name] = describe(w @ (choice * diff.mean(1) / 2))
    for name, deadline in (("both_by_earlier_k", pre.min(axis=1)), ("both_by_later_k", pre.max(axis=1))):
        outcome = (times > 0) & (times <= deadline[:, None, None])
        diff = outcome[:, :, 0].astype(float) - outcome[:, :, 1]
        gains[name] = describe(w @ (choice * diff.mean(1) / 2))
    capped = np.where(times > 0, times, 26)
    gains["mean_steps_saved"] = describe(w @ (choice * (capped[:, :, 1] - capped[:, :, 0]).mean(1) / 2))
    return dict(n=len(rows), **gains)


def historical():
    nat = {b: [] for b in ("factual-support", "prospective", "task-units")}
    pair = {b: [] for b in ("equal-source", "mean-edit")}
    for task in TASKS:
        for r in read(ROOT / "first-hit" / task / "paths-natural.json"):
            nat["factual-support"].append(dict(task=task, group=r["episode"] // 101 if task == "pusht" else r["episode"],
                                               before=r["before"]["first"], after=r["after"]["first"]))
        for r in read(ROOT/"path-margin"/f"transfer-{task}-paths.json"):
            if r["steps"][0]:
                nat[r["batch"]].append(dict(task=task, group=r["group"], before=r["steps"][0], after=r["steps"][1]))
        for b in pair:
            for r in read(ROOT / "first-hit" / task / f"paths-{b}.json"):
                pair[b].append(dict(task=task, group=r["episode"] // 101 if task == "pusht" else r["episode"],
                                    before=[a["first"] for a in r["before"]],
                                    after=[[a["first"] for a in seed] for seed in r["after"]]))
    return nat, pair


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "historical":
        nat, pair = historical()
    else:
        assert mode == "fresh"
        from time_warning_report import load_runs
        rows = load_runs()
        nat = {label: [dict(task=r["task"], group=r["group"], before=r["before"][0], after=r["full"][0])
                       for r in rows if r["before"][0] and (label == "all" or not r["initial"])]
               for label in ("all", "outside")}
        pair = {"all": [dict(task=r["task"], group=r["group"], before=r["before"], after=[r["full"]])
                        for r in rows if all(r["before"])]}
    out = dict(natural={b: dict(full=natural(v), common_grace=natural([r for r in v if r["before"] <= 20]))
                        for b, v in nat.items()}, paired={b: pairs(v) for b, v in pair.items()})
    (DEST / f"time-recovery-{mode}.json").write_text(json.dumps(out, indent=2, allow_nan=False))
