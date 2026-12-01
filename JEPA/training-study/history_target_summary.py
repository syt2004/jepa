"""Pair runs by initialization and physical start. Each start keeps its entire action menu."""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(name, task):
    return json.loads((HERE / f"{name}-{task}.json").read_text())


def contrast(rows, method, reference, metric):
    def counts(mode):
        if metric == "contrast":
            return tuple(np.asarray([r[k] for r in rows[mode]]) for k in
                         ("contrast_error", "contrast_energy"))
        return tuple(np.asarray([r[metric][k] for r in rows[mode]]) for k in
                     ("correct", "trials"))

    a, b = counts(method)
    c, d = counts(reference)
    if metric != "contrast":
        np.testing.assert_equal(b, d)
    rng = np.random.default_rng(659807)
    seeds = rng.integers(a.shape[0], size=(10000, a.shape[0], 1))
    starts = rng.integers(a.shape[1], size=(10000, 1, a.shape[1]))

    def difference(a, b, c, d):
        return 100 * (a / b - c / d)

    draws = [x[seeds, starts].sum((1, 2)) for x in (a, b, c, d)]
    valid = (draws[1] > 0) & (draws[3] > 0)
    values = difference(*(x[valid] for x in draws))
    return [float(difference(*(x.sum() for x in (a, b, c, d)))),
            *np.quantile(values, [.025, .975]).tolist()]


def main():
    out = {}
    for task in ("reacher", "pusht", "cube", "tworooms"):
        base = load("history-target-credit", task)
        enc = load("history-representation-credit", task)
        for key in ("seeds", "fit", "log_holdout", "branch_holdout", "updates"):
            assert base[key] == enc[key]
        assert set(base["fit"]).isdisjoint(base["branch_holdout"] + base["log_holdout"])
        rows = dict(base["rows"], **enc["rows"])
        result = {}
        for mode, controls in (("long", ("ordinary", "short", "random")),
                               ("long_encoder", ("ordinary", "short_encoder", "random_encoder", "long_everywhere"))):
            result[mode] = {ref: {k: contrast(rows, mode, ref, k) for k in ("rollout", "images", "contrast")}
                            for ref in controls}
        out[task] = result
        print(task, {mode: {ref: np.round(vals["rollout"], 2).tolist()
                            for ref, vals in refs.items()} for mode, refs in result.items()})
    (HERE / "history-target-summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
