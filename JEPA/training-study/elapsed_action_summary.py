"""Pair all contrasts within seed and held-out start."""
import json
from pathlib import Path

import numpy as np

from spatial_current_summary import paired


root = Path(__file__).resolve().parent


def collect(task):
    read = lambda label: json.loads((root / f"{label}-{task}.json").read_bytes())
    pilot = read("elapsed-action-pilot")
    confirm = read("elapsed-action-confirm")
    assert pilot["train"] == confirm["train"]
    assert pilot["held"] == confirm["first_ids"]
    assert set(pilot["seeds"]).isdisjoint(confirm["seeds"])
    assert set(pilot["held"]).isdisjoint(confirm["held"])
    assert set(pilot["train"]).isdisjoint(pilot["held"] + confirm["held"])
    out = {}
    for name, runs, old in (("pilot", pilot, False), ("replication_old", confirm, True),
                            ("replication_new", confirm, False)):
        rows = {k: [{"eval": r["first_bank"] if old else r} for r in records]
                for k, records in runs["rows"].items()}
        accuracy = {k: 100 * sum(sum(r["eval"]["correct"]) for r in recs) /
                    sum(sum(r["eval"]["count"]) for r in recs) for k, recs in rows.items()}
        differences = {k: {field: paired(rows, "clock", k, "eval", field)
                           for field in ("correct", "regret", "context_advantage")}
                       for k in rows if k != "clock"}
        timer = lambda k: np.array([r["seconds"] for r in runs["rows"][k]])
        out[name] = dict(accuracy=accuracy, differences=differences,
                         median_clock_live_time_ratio=float(np.median(timer("clock") / timer("live"))))
    advantages = np.array(read("action-landmarks")["true_context_advantage"])
    rng = np.random.default_rng(9227)
    replicates = rng.choice(advantages, (5000, len(advantages))).mean(1)
    out["deployed_context_advantage"] = [float(advantages.mean()), *np.percentile(replicates, [2.5, 97.5]).tolist()]
    return out


if __name__ == "__main__":
    out = {t: collect(t) for t in ("reacher", "pusht", "cube", "tworooms")}
    (root / "elapsed-action-summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
