"""Compare physical rankings with training seeds and replay starts paired."""
import json
from pathlib import Path

import numpy as np

from reference_credit_summary import scores


HERE = Path(__file__).resolve().parent


def read(stem, task):
    return json.loads((HERE / f"{stem}-{task}.json").read_bytes())


def summarize(task):
    original = read("assignment-pixels", task)
    centered = read("assignment-orthogonal", task)
    assert all(original[k] == centered[k] for k in ("train", "old", "new", "steps", "seeds"))
    assert set(original["train"]).isdisjoint(original["old"] + original["new"])
    assert set(original["old"]).isdisjoint(original["new"])
    runs = original["runs"] | centered["runs"]
    panels = {}
    for panel in ("old", "new"):
        observations = {mode: [seed[panel] for seed in seeds] for mode, seeds in runs.items()}
        panels[panel] = {control: scores(observations["orthogonal"], observations[control])
                         for control in ("native", "two_step", "balanced", "uniform", "marginal", "wrong_weight")}
    records = read("assignment-evidence", task)
    heads = {}
    for name, record in records["heads"].items():
        r = record["twelve"]
        heads[name] = 100 * (1 - np.sum(r["real"]) / np.sum(r["native"]))
    return dict(starts=len(original["new"]), seeds=original["seeds"], panels=panels,
                head_error_decrease=heads, mean_swap_weight=original["mean_weight"])


if __name__ == "__main__":
    data = {t: summarize(t) for t in ("reacher", "pusht", "cube", "tworooms")}
    (HERE / "assignment-odds-summary.json").write_text(json.dumps(data, allow_nan=False))
    for task, row in data.items():
        for panel, cols in row["panels"].items():
            print(task, panel, {c: (round(r["pp"], 2), np.round(r["interval"], 2).tolist(),
                                     round(r["regret_decrease"], 5)) for c, r in cols.items()})
        print(task, "head", {c:round(v, 2) for c, v in row["head_error_decrease"].items()})
